//! Dump the structural features of Vine's inferred types and of the VIR
//! lowering (distiller output, then the normalized + analyzed VIR) for one
//! Vine program.
//!
//! The Vine compiler pipeline is: loader → charter → resolver (type
//! inference, produces TIR) → distiller (TIR → VIR stacked flow graph) →
//! normalizer → analyzer → emitter.  This program runs the compiler through
//! `Compiler::check`, captures the raw distilled VIR through the compiler's
//! `Hooks::distill` hook, and then reads the fully typed TIR plus the final
//! VIR from the compiler's public fields.  It never emits Ivy nets.
//!
//! Output is one JSON document on stdout (or `--out FILE`).

use std::{
  collections::{BTreeMap, HashMap},
  env, fs,
  path::PathBuf,
  process::exit,
};

use serde::Serialize;
use vine::{
  compiler::{Compiler, Hooks},
  components::loader::{Loader, RealFS},
  structures::{
    ast::{Ident, Span},
    chart::{Chart, ConstId, FnId, GenericsKind},
    diag::FileInfo,
    resolutions::{Fragment, FragmentId, Rels},
    tir::{Tir, TirExpr, TirExprKind, TirExprLetKind, TirPat, TirPatKind},
    types::{Type, Types},
    vir::{Header, Interface, InterfaceKind, Invocation, Port, PortKind, Stage, Step, Vir},
  },
};
use vine_util::idx::IdxVec;

// ---------------------------------------------------------------------------
// CLI

struct Options {
  main: PathBuf,
  root: PathBuf,
  out: Option<PathBuf>,
  no_root: bool,
  all_fragments: bool,
  main_path: Option<Vec<Ident>>,
  config: HashMap<String, String>,
}

fn usage() -> ! {
  eprintln!(
    "usage: vine-lowering-dump <main.vi | dir> [--root <vine root dir>] [--no-root] \
     [--all-fragments] [--main <path>] [--no-main] [--config KEY VALUE] [--out <json>]\n\
     By default only fragments defined in the main module are dumped; \
     --all-fragments also dumps every library fragment (the Vine root)."
  );
  exit(2)
}

fn parse_options() -> Options {
  let mut args = env::args().skip(1);
  let mut main = None;
  let mut root = None;
  let mut out = None;
  let mut no_root = false;
  let mut all_fragments = false;
  let mut main_path = Some(vec![Ident("main".to_owned())]);
  let mut config = HashMap::new();
  while let Some(arg) = args.next() {
    match arg.as_str() {
      "--root" => root = Some(PathBuf::from(args.next().unwrap_or_else(|| usage()))),
      "--out" => out = Some(PathBuf::from(args.next().unwrap_or_else(|| usage()))),
      "--no-root" => no_root = true,
      "--all-fragments" => all_fragments = true,
      "--no-main" => main_path = None,
      "--main" => {
        let path = args.next().unwrap_or_else(|| usage());
        main_path = Some(path.split("::").map(|s| Ident(s.to_owned())).collect());
      }
      "--config" => {
        let key = args.next().unwrap_or_else(|| usage());
        let value = args.next().unwrap_or_else(|| usage());
        config.insert(key, value);
      }
      "-h" | "--help" => usage(),
      _ if main.is_none() => main = Some(PathBuf::from(arg)),
      _ => usage(),
    }
  }
  let main = main.unwrap_or_else(|| usage());
  let root = root.unwrap_or_else(default_root);
  Options { main, root, out, no_root, all_fragments, main_path, config }
}

fn default_root() -> PathBuf {
  if let Ok(path) = env::var("VINE_ROOT_PATH") {
    return PathBuf::from(path);
  }
  let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
  path.push("../../third_party/vine/root");
  path
}

// ---------------------------------------------------------------------------
// JSON shapes

#[derive(Serialize)]
struct Dump {
  vine_root: String,
  main: String,
  ok: bool,
  errors: Vec<String>,
  warnings: usize,
  chart: ChartSummary,
  fragment_total: usize,
  fragment_scope: String,
  structs: Vec<StructDump>,
  fragments: Vec<FragmentDump>,
  totals: Totals,
}

#[derive(Serialize)]
struct ChartSummary {
  defs: usize,
  concrete_fns: usize,
  concrete_consts: usize,
  structs: usize,
  enums: usize,
  unions: usize,
  traits: usize,
  impls: usize,
  opaque_types: usize,
  type_aliases: usize,
}

#[derive(Serialize)]
struct StructDump {
  id: usize,
  name: String,
  path: String,
  type_params: Vec<String>,
  self_dual: bool,
  content: String,
  features: TypeFeatures,
}

#[derive(Serialize)]
struct FragmentDump {
  id: usize,
  path: String,
  file: Option<String>,
  line: Option<usize>,
  impl_params: usize,
  frameless: bool,
  type_params: Vec<String>,
  signature: Signature,
  tir: TirDump,
  vir_distilled: Option<VirDump>,
  vir_final: VirDump,
}

#[derive(Serialize)]
struct Signature {
  params: Vec<String>,
  ret: String,
  param_features: Vec<TypeFeatures>,
  ret_features: TypeFeatures,
}

#[derive(Serialize)]
struct TirDump {
  expr_count: usize,
  pat_count: usize,
  max_expr_depth: usize,
  expr_kinds: BTreeMap<String, usize>,
  pat_kinds: BTreeMap<String, usize>,
  locals: Vec<LocalDump>,
  closures: usize,
  calls: Vec<CallDump>,
  const_rels: Vec<String>,
  expr_types: Vec<ExprTypeDump>,
  type_census: TypeCensus,
}

#[derive(Serialize)]
struct LocalDump {
  local: usize,
  ty: String,
  features: TypeFeatures,
}

#[derive(Serialize)]
struct CallDump {
  rel: usize,
  target: String,
  impl_args: usize,
  arg_types: Vec<String>,
  ret_type: String,
}

#[derive(Serialize)]
struct ExprTypeDump {
  kind: String,
  depth: usize,
  ty: String,
  line: Option<usize>,
}

#[derive(Serialize, Default)]
struct TypeCensus {
  distinct: usize,
  constructors: BTreeMap<String, usize>,
  max_depth: usize,
  max_width: usize,
  inverted: usize,
  uninferred: usize,
  nodes: usize,
  expanded_max_depth: usize,
  expanded_max_width: usize,
  expanded_nodes: usize,
  expanded_constructors: BTreeMap<String, usize>,
  shown: BTreeMap<String, usize>,
}

#[derive(Serialize)]
struct VirDump {
  layers: Vec<LayerDump>,
  layer_depth: usize,
  interfaces: Vec<InterfaceDump>,
  stages: Vec<StageDump>,
  locals: Vec<VirLocalDump>,
  closures: usize,
  fn_rels: Vec<String>,
  const_rels: Vec<String>,
  step_kinds: BTreeMap<String, usize>,
  header_kinds: BTreeMap<String, usize>,
  interface_kinds: BTreeMap<String, usize>,
  wires: usize,
  ports: usize,
  port_kinds: BTreeMap<String, usize>,
  port_type_census: TypeCensus,
}

#[derive(Serialize)]
struct LayerDump {
  id: usize,
  parent: Option<usize>,
  depth: usize,
  stages: Vec<usize>,
}

#[derive(Serialize)]
struct InterfaceDump {
  id: usize,
  layer: usize,
  kind: String,
  stages: Vec<usize>,
  incoming: usize,
  inline: bool,
  interior: Option<usize>,
  exterior: Option<usize>,
  wires: BTreeMap<usize, [bool; 3]>,
}

#[derive(Serialize)]
struct StageDump {
  id: usize,
  line: Option<usize>,
  layer: usize,
  interface: usize,
  header: String,
  header_ports: Vec<PortDump>,
  declarations: Vec<usize>,
  steps: Vec<StepDump>,
  transfer: Option<TransferDump>,
  wires: usize,
}

#[derive(Serialize)]
struct StepDump {
  kind: String,
  detail: Option<String>,
  line: Option<usize>,
  ports: Vec<PortDump>,
}

#[derive(Serialize)]
struct PortDump {
  kind: String,
  ty: String,
}

#[derive(Serialize)]
struct TransferDump {
  interface: usize,
  data: Option<PortDump>,
}

#[derive(Serialize)]
struct VirLocalDump {
  local: usize,
  ty: String,
  inverted: bool,
  fork: Option<String>,
  drop: Option<String>,
  self_inverse: bool,
}

#[derive(Serialize, Default)]
struct Totals {
  fragments: usize,
  tir_exprs: usize,
  tir_pats: usize,
  tir_locals: usize,
  tir_calls: usize,
  expr_kinds: BTreeMap<String, usize>,
  distilled_stages: usize,
  distilled_steps: usize,
  distilled_interfaces: usize,
  distilled_layers: usize,
  distilled_max_layer_depth: usize,
  distilled_step_kinds: BTreeMap<String, usize>,
  distilled_interface_kinds: BTreeMap<String, usize>,
  final_stages: usize,
  final_steps: usize,
  final_interfaces: usize,
  final_layers: usize,
  final_wires: usize,
  final_step_kinds: BTreeMap<String, usize>,
  final_interface_kinds: BTreeMap<String, usize>,
  type_constructors: BTreeMap<String, usize>,
  max_type_depth: usize,
  expanded_type_constructors: BTreeMap<String, usize>,
  expanded_max_type_depth: usize,
  expanded_max_type_width: usize,
  struct_max_expanded_depth: usize,
  struct_max_expanded_width: usize,
}

// ---------------------------------------------------------------------------
// Type feature extraction from Vine's rendered type syntax.
//
// `Types::kind` is crate-private, so structure is recovered from the exact
// grammar `Types::show` prints: `~T` (inverse), `?N` (uninferred variable),
// `_` (default), `(a, b)` / `(a,)` (tuple), `{}` / `{ k: v }` (object), `&T`
// (reference), `.key` (key), `fn path` (fn item), `fn<sigil> <n>(a: T) -> R`
// (closure), `Name[params]` (struct/enum/union/opaque/param), `if const path
// { T } else { T }`, `!` (never), `??` (error).

#[derive(Serialize, Clone, Default)]
struct TypeFeatures {
  constructor: String,
  nodes: usize,
  depth: usize,
  max_width: usize,
  inverted: usize,
  uninferred: usize,
  nominal: Vec<String>,
  constructors: BTreeMap<String, usize>,
  parsed: bool,
  /// Depth / node count / width once every user struct named in the type is
  /// replaced by its declared content (recursively, cycle-guarded), so that a
  /// nominal wrapper over an object of tensors counts as deep as it really is.
  expanded_depth: usize,
  expanded_nodes: usize,
  expanded_max_width: usize,
  expanded_constructors: BTreeMap<String, usize>,
}

/// Struct name → rendered content type, used to expand nominal types.
type StructContents = HashMap<String, String>;

struct TypeParser<'a> {
  src: &'a [u8],
  pos: usize,
  features: TypeFeatures,
  structs: Option<&'a StructContents>,
  stack: Vec<String>,
}

impl<'a> TypeParser<'a> {
  fn parse(src: &'a str, structs: &'a StructContents) -> TypeFeatures {
    let mut features = Self::parse_with(src, None);
    if features.parsed {
      let expanded = Self::parse_with(src, Some(structs));
      features.expanded_depth = expanded.depth;
      features.expanded_nodes = expanded.nodes;
      features.expanded_max_width = expanded.max_width;
      features.expanded_constructors = expanded.constructors;
    } else {
      features.expanded_depth = features.depth;
      features.expanded_nodes = features.nodes;
      features.expanded_max_width = features.max_width;
    }
    features
  }

  fn parse_with(src: &'a str, structs: Option<&'a StructContents>) -> TypeFeatures {
    let mut parser = TypeParser {
      src: src.as_bytes(),
      pos: 0,
      features: TypeFeatures::default(),
      structs,
      stack: Vec::new(),
    };
    match parser.ty(1) {
      Some(constructor) if parser.pos == parser.src.len() => {
        parser.features.constructor = constructor;
        parser.features.parsed = true;
      }
      _ => {
        parser.features = TypeFeatures::default();
        parser.features.constructor = "unparsed".to_owned();
        parser.features.nodes = 1;
        parser.features.depth = 1;
      }
    }
    parser.features
  }

  fn expand(&mut self, name: &str, depth: usize) {
    let Some(structs) = self.structs else { return };
    let Some(content) = structs.get(name) else { return };
    if self.stack.iter().any(|n| n == name) {
      return;
    }
    self.stack.push(name.to_owned());
    let mut inner = TypeParser {
      src: content.as_bytes(),
      pos: 0,
      features: std::mem::take(&mut self.features),
      structs: self.structs,
      stack: std::mem::take(&mut self.stack),
    };
    let _ = inner.ty(depth + 1);
    self.features = inner.features;
    self.stack = inner.stack;
    self.stack.pop();
  }

  fn peek(&self) -> Option<u8> {
    self.src.get(self.pos).copied()
  }

  fn eat(&mut self, s: &str) -> bool {
    if self.src[self.pos..].starts_with(s.as_bytes()) {
      self.pos += s.len();
      true
    } else {
      false
    }
  }

  fn skip_ws(&mut self) {
    while self.peek() == Some(b' ') {
      self.pos += 1;
    }
  }

  fn record(&mut self, constructor: &str, depth: usize, width: usize) -> String {
    self.features.nodes += 1;
    self.features.depth = self.features.depth.max(depth);
    self.features.max_width = self.features.max_width.max(width);
    *self.features.constructors.entry(constructor.to_owned()).or_default() += 1;
    constructor.to_owned()
  }

  fn ident(&mut self) -> Option<String> {
    let start = self.pos;
    while let Some(c) = self.peek() {
      if c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80 {
        self.pos += 1;
      } else {
        break;
      }
    }
    (self.pos > start).then(|| String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
  }

  fn path(&mut self) -> Option<String> {
    let start = self.pos;
    while let Some(c) = self.peek() {
      if c.is_ascii_alphanumeric() || c == b'_' || c == b':' || c == b'#' || c == b'.' || c >= 0x80
      {
        self.pos += 1;
      } else {
        break;
      }
    }
    (self.pos > start).then(|| String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
  }

  fn list(&mut self, close: u8, depth: usize) -> Option<usize> {
    let mut count = 0;
    loop {
      self.skip_ws();
      if self.peek() == Some(close) {
        self.pos += 1;
        return Some(count);
      }
      self.ty(depth)?;
      count += 1;
      self.skip_ws();
      if self.eat(",") {
        continue;
      }
      if self.peek() == Some(close) {
        self.pos += 1;
        return Some(count);
      }
      return None;
    }
  }

  fn ty(&mut self, depth: usize) -> Option<String> {
    self.skip_ws();
    if self.eat("~") {
      self.features.inverted += 1;
      self.record("inverse", depth, 1);
      return self.ty(depth + 1).map(|_| "inverse".to_owned());
    }
    if self.eat("??") {
      return Some(self.record("error", depth, 0));
    }
    if self.eat("?") {
      self.ident()?;
      self.features.uninferred += 1;
      return Some(self.record("var", depth, 0));
    }
    if self.eat("!") {
      return Some(self.record("never", depth, 0));
    }
    if self.eat("(") {
      let width = self.list(b')', depth + 1)?;
      return Some(self.record("tuple", depth, width));
    }
    if self.eat("{") {
      self.skip_ws();
      if self.eat("}") {
        return Some(self.record("object", depth, 0));
      }
      let mut width = 0;
      loop {
        self.skip_ws();
        self.ident()?;
        self.skip_ws();
        if !self.eat(":") {
          return None;
        }
        self.ty(depth + 1)?;
        width += 1;
        self.skip_ws();
        if self.eat(",") {
          continue;
        }
        if self.eat("}") {
          break;
        }
        return None;
      }
      return Some(self.record("object", depth, width));
    }
    if self.eat("&") {
      self.record("ref", depth, 1);
      return self.ty(depth + 1).map(|_| "ref".to_owned());
    }
    if self.eat(".") {
      self.ident()?;
      return Some(self.record("key", depth, 0));
    }
    if self.eat("if const ") {
      self.path()?;
      self.skip_ws();
      if !self.eat("{") {
        return None;
      }
      self.ty(depth + 1)?;
      self.skip_ws();
      if !self.eat("}") {
        return None;
      }
      let mut width = 1;
      self.skip_ws();
      if self.eat("else {") {
        self.ty(depth + 1)?;
        self.skip_ws();
        if !self.eat("}") {
          return None;
        }
        width = 2;
      }
      return Some(self.record("if_const", depth, width));
    }
    if self.eat("fn") {
      // closure: `fn<sigil> <n>(params) -> ret`
      let save = self.pos;
      let _sigil = self.eat("*") || self.eat("+") || self.eat("?");
      if self.eat(" <") {
        self.ident()?;
        if !self.eat(">") {
          return None;
        }
        if !self.eat("(") {
          return None;
        }
        let mut width = 0;
        loop {
          self.skip_ws();
          if self.eat(")") {
            break;
          }
          if !self.eat("...") {
            self.ident()?;
          }
          self.skip_ws();
          if !self.eat(":") {
            return None;
          }
          self.ty(depth + 1)?;
          width += 1;
          self.skip_ws();
          if self.eat(",") {
            continue;
          }
          if self.eat(")") {
            break;
          }
          return None;
        }
        self.skip_ws();
        if self.eat("->") {
          self.ty(depth + 1)?;
          width += 1;
        }
        return Some(self.record("closure", depth, width));
      }
      self.pos = save;
      if self.eat(" ") {
        let path = self.path()?;
        self.features.nominal.push(format!("fn {path}"));
        return Some(self.record("fn", depth, 0));
      }
      return None;
    }
    if self.eat("_") && !self.peek().is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_') {
      return Some(self.record("default", depth, 0));
    }
    let name = self.ident()?;
    let mut width = 0;
    if self.eat("[") {
      width = self.list(b']', depth + 1)?;
    }
    self.features.nominal.push(name.clone());
    let constructor = self.record("nominal", depth, width);
    self.expand(&name, depth);
    Some(constructor)
  }
}

impl TypeCensus {
  fn add(&mut self, shown: &str, structs: &StructContents) {
    let features = TypeParser::parse(shown, structs);
    let first = !self.shown.contains_key(shown);
    *self.shown.entry(shown.to_owned()).or_default() += 1;
    if first {
      self.distinct += 1;
    }
    for (constructor, count) in &features.constructors {
      *self.constructors.entry(constructor.clone()).or_default() += count;
    }
    self.max_depth = self.max_depth.max(features.depth);
    self.max_width = self.max_width.max(features.max_width);
    self.inverted += features.inverted;
    self.uninferred += features.uninferred;
    self.nodes += features.nodes;
    self.expanded_max_depth = self.expanded_max_depth.max(features.expanded_depth);
    self.expanded_max_width = self.expanded_max_width.max(features.expanded_max_width);
    self.expanded_nodes += features.expanded_nodes;
    for (constructor, count) in &features.expanded_constructors {
      *self.expanded_constructors.entry(constructor.clone()).or_default() += count;
    }
  }
}

// ---------------------------------------------------------------------------
// Names

fn fn_name(chart: &Chart, fn_id: FnId) -> String {
  match fn_id {
    FnId::Concrete(id) => chart.defs[chart.concrete_fns[id].def].path.clone(),
    FnId::Abstract(trait_id, fn_id) => {
      let trait_ = &chart.traits[trait_id];
      format!("{}::{}", chart.defs[trait_.def].path, trait_.fns[fn_id].name.0)
    }
  }
}

fn const_name(chart: &Chart, const_id: ConstId) -> String {
  match const_id {
    ConstId::Concrete(id) => chart.defs[chart.concrete_consts[id].def].path.clone(),
    ConstId::Abstract(trait_id, const_id) => {
      let trait_ = &chart.traits[trait_id];
      format!("{}::{}", chart.defs[trait_.def].path, trait_.consts[const_id].name.0)
    }
  }
}

fn rels_dump(chart: &Chart, rels: &Rels) -> (Vec<String>, Vec<String>) {
  let fns = rels
    .fns
    .values()
    .map(|(fn_id, impls)| format!("{}<{} impls>", fn_name(chart, *fn_id), impls.len()))
    .collect();
  let consts = rels
    .consts
    .values()
    .map(|(const_id, impls)| format!("{}<{} impls>", const_name(chart, *const_id), impls.len()))
    .collect();
  (fns, consts)
}

fn span_location(files: &IdxVec<vine::components::loader::FileId, FileInfo>, span: Span) -> (Option<String>, Option<usize>) {
  if span == Span::NONE {
    return (None, None);
  }
  let Some(file) = files.get(span.file) else { return (None, None) };
  let line = file.line_starts.partition_point(|&start| start <= span.start);
  (Some(file.name.clone()), Some(line))
}

// ---------------------------------------------------------------------------
// TIR

/// Resolves spans to 1-based lines within one file (the main module file);
/// spans in other files map to `None` so the pairing stays file-local.
#[derive(Clone, Copy)]
struct LineMap<'a> {
  file: Option<vine::components::loader::FileId>,
  files: &'a IdxVec<vine::components::loader::FileId, FileInfo>,
}

impl LineMap<'_> {
  fn line(&self, span: Span) -> Option<usize> {
    if span == Span::NONE || Some(span.file) != self.file {
      return None;
    }
    let file = self.files.get(span.file)?;
    Some(file.line_starts.partition_point(|&start| start <= span.start))
  }
}

struct TirWalker<'a> {
  chart: &'a Chart,
  types: &'a Types,
  structs: &'a StructContents,
  lines: LineMap<'a>,
  dump: TirDump,
}

fn expr_kind_name(kind: &TirExprKind) -> &'static str {
  match kind {
    TirExprKind::Hole => "Hole",
    TirExprKind::Const(_) => "Const",
    TirExprKind::Fn => "Fn",
    TirExprKind::Local(_) => "Local",
    TirExprKind::Closure(_) => "Closure",
    TirExprKind::Do(..) => "Do",
    TirExprKind::Assign(..) => "Assign",
    TirExprKind::Match(..) => "Match",
    TirExprKind::If(..) => "If",
    TirExprKind::When(..) => "When",
    TirExprKind::While(..) => "While",
    TirExprKind::Loop(..) => "Loop",
    TirExprKind::For(..) => "For",
    TirExprKind::Return(_) => "Return",
    TirExprKind::Break(..) => "Break",
    TirExprKind::Continue(_) => "Continue",
    TirExprKind::Ref(_) => "Ref",
    TirExprKind::Deref(_) => "Deref",
    TirExprKind::Inverse(_) => "Inverse",
    TirExprKind::Place(..) => "Place",
    TirExprKind::Composite(_) => "Composite",
    TirExprKind::List(_) => "List",
    TirExprKind::Field(..) => "Field",
    TirExprKind::Call(..) => "Call",
    TirExprKind::Index(..) => "Index",
    TirExprKind::Rewrap(_) => "Rewrap",
    TirExprKind::Enum(..) => "Enum",
    TirExprKind::Bool(_) => "Bool",
    TirExprKind::Not(_) => "Not",
    TirExprKind::Is(..) => "Is",
    TirExprKind::LogicalOp(..) => "LogicalOp",
    TirExprKind::Try(..) => "Try",
    TirExprKind::N32(_) => "N32",
    TirExprKind::F32(_) => "F32",
    TirExprKind::F64(_) => "F64",
    TirExprKind::Nat(_) => "Nat",
    TirExprKind::Char(_) => "Char",
    TirExprKind::String(..) => "String",
    TirExprKind::InlineIvy(..) => "InlineIvy",
    TirExprKind::CallAssign(..) => "CallAssign",
    TirExprKind::CallCompare(..) => "CallCompare",
    TirExprKind::Let(..) => "Let",
    TirExprKind::Seq(..) => "Seq",
    TirExprKind::Error(_) => "Error",
  }
}

fn pat_kind_name(kind: &TirPatKind) -> &'static str {
  match kind {
    TirPatKind::Hole => "Hole",
    TirPatKind::Struct(_) => "Struct",
    TirPatKind::Enum(..) => "Enum",
    TirPatKind::Union(_) => "Union",
    TirPatKind::Local(_) => "Local",
    TirPatKind::Ref(_) => "Ref",
    TirPatKind::Deref(_) => "Deref",
    TirPatKind::Inverse(_) => "Inverse",
    TirPatKind::Composite(_) => "Composite",
    TirPatKind::Error(_) => "Error",
  }
}

impl TirWalker<'_> {
  fn show(&self, ty: Type) -> String {
    self.types.show(self.chart, ty)
  }

  fn pat(&mut self, pat: &TirPat) {
    self.dump.pat_count += 1;
    *self.dump.pat_kinds.entry(pat_kind_name(&pat.kind).to_owned()).or_default() += 1;
    let shown = self.show(pat.ty);
    self.dump.type_census.add(&shown, self.structs);
    match &*pat.kind {
      TirPatKind::Hole | TirPatKind::Local(_) | TirPatKind::Error(_) => {}
      TirPatKind::Struct(inner)
      | TirPatKind::Enum(_, _, inner)
      | TirPatKind::Union(inner)
      | TirPatKind::Ref(inner)
      | TirPatKind::Deref(inner)
      | TirPatKind::Inverse(inner) => self.pat(inner),
      TirPatKind::Composite(pats) => pats.iter().for_each(|p| self.pat(p)),
    }
  }

  fn expr(&mut self, expr: &TirExpr, depth: usize, rels: &Rels) {
    self.dump.expr_count += 1;
    self.dump.max_expr_depth = self.dump.max_expr_depth.max(depth);
    let kind = expr_kind_name(&expr.kind);
    *self.dump.expr_kinds.entry(kind.to_owned()).or_default() += 1;
    let shown = self.show(expr.ty);
    self.dump.type_census.add(&shown, self.structs);
    self.dump.expr_types.push(ExprTypeDump {
      kind: kind.to_owned(),
      depth,
      ty: shown.clone(),
      line: self.lines.line(expr.span),
    });
    let d = depth + 1;
    match &*expr.kind {
      TirExprKind::Hole
      | TirExprKind::Const(_)
      | TirExprKind::Fn
      | TirExprKind::Local(_)
      | TirExprKind::Closure(_)
      | TirExprKind::Continue(_)
      | TirExprKind::Bool(_)
      | TirExprKind::N32(_)
      | TirExprKind::F32(_)
      | TirExprKind::F64(_)
      | TirExprKind::Nat(_)
      | TirExprKind::Char(_)
      | TirExprKind::Error(_) => {}
      TirExprKind::Do(_, e)
      | TirExprKind::Loop(_, e)
      | TirExprKind::Ref(e)
      | TirExprKind::Deref(e)
      | TirExprKind::Inverse(e)
      | TirExprKind::Field(e, _, _)
      | TirExprKind::Rewrap(e)
      | TirExprKind::Enum(_, _, e)
      | TirExprKind::Not(e)
      | TirExprKind::Try(_, _, e) => self.expr(e, d, rels),
      TirExprKind::Return(e) | TirExprKind::Break(_, e) => {
        if let Some(e) = e {
          self.expr(e, d, rels);
        }
      }
      TirExprKind::Assign(_, a, b)
      | TirExprKind::Place(a, b)
      | TirExprKind::Index(a, b)
      | TirExprKind::LogicalOp(_, a, b)
      | TirExprKind::Seq(a, b) => {
        self.expr(a, d, rels);
        self.expr(b, d, rels);
      }
      TirExprKind::CallAssign(rel, a, b) => {
        self.record_call(*rel, [a, b].into_iter(), expr.ty, rels);
        self.expr(a, d, rels);
        self.expr(b, d, rels);
      }
      TirExprKind::Match(scrutinee, arms) => {
        self.expr(scrutinee, d, rels);
        for (pat, arm) in arms {
          self.pat(pat);
          self.expr(arm, d, rels);
        }
      }
      TirExprKind::If(cond, then, else_) => {
        self.expr(cond, d, rels);
        self.expr(then, d, rels);
        if let Some(e) = else_ {
          self.expr(e, d, rels);
        }
      }
      TirExprKind::When(_, arms, else_) => {
        for (cond, body) in arms {
          self.expr(cond, d, rels);
          self.expr(body, d, rels);
        }
        if let Some(e) = else_ {
          self.expr(e, d, rels);
        }
      }
      TirExprKind::While(_, cond, body, else_) => {
        self.expr(cond, d, rels);
        self.expr(body, d, rels);
        if let Some(e) = else_ {
          self.expr(e, d, rels);
        }
      }
      TirExprKind::For(_, rel, pat, iter, body, else_) => {
        self.record_call(*rel, [iter].into_iter(), expr.ty, rels);
        self.pat(pat);
        self.expr(iter, d, rels);
        self.expr(body, d, rels);
        if let Some(e) = else_ {
          self.expr(e, d, rels);
        }
      }
      TirExprKind::Composite(es) | TirExprKind::List(es) => {
        es.iter().for_each(|e| self.expr(e, d, rels));
      }
      TirExprKind::Call(rel, args) => {
        self.record_call(*rel, args.iter(), expr.ty, rels);
        args.iter().for_each(|e| self.expr(e, d, rels));
      }
      TirExprKind::Is(e, pat) => {
        self.expr(e, d, rels);
        self.pat(pat);
      }
      TirExprKind::String(_, parts) => {
        parts.iter().for_each(|(e, _)| self.expr(e, d, rels));
      }
      TirExprKind::InlineIvy(_, _, parts) => {
        parts.iter().for_each(|(_, e)| self.expr(e, d, rels));
      }
      TirExprKind::CallCompare(first, rest) => {
        self.expr(first, d, rels);
        for (rel, e) in rest {
          self.record_call(*rel, [e].into_iter(), expr.ty, rels);
          self.expr(e, d, rels);
        }
      }
      TirExprKind::Let(pat, kind, body) => {
        self.pat(pat);
        if let TirExprLetKind::Init(init) = kind {
          self.expr(init, d, rels);
        }
        self.expr(body, d, rels);
      }
    }
  }

  fn record_call<'e>(
    &mut self,
    rel: vine::structures::resolutions::FnRelId,
    args: impl Iterator<Item = &'e TirExpr>,
    ret: Type,
    rels: &Rels,
  ) {
    let (fn_id, impls) = &rels.fns[rel];
    self.dump.calls.push(CallDump {
      rel: rel.0,
      target: fn_name(self.chart, *fn_id),
      impl_args: impls.len(),
      arg_types: args.map(|a| self.show(a.ty)).collect(),
      ret_type: self.show(ret),
    });
  }
}

fn tir_dump(
  chart: &Chart,
  structs: &StructContents,
  lines: LineMap<'_>,
  tir: &Tir,
) -> (TirDump, Signature) {
  let mut walker = TirWalker {
    chart,
    types: &tir.types,
    structs,
    lines,
    dump: TirDump {
      expr_count: 0,
      pat_count: 0,
      max_expr_depth: 0,
      expr_kinds: BTreeMap::new(),
      pat_kinds: BTreeMap::new(),
      locals: Vec::new(),
      closures: tir.closures.len(),
      calls: Vec::new(),
      const_rels: Vec::new(),
      expr_types: Vec::new(),
      type_census: TypeCensus::default(),
    },
  };
  let mut params = Vec::new();
  if let Some(pats) = &tir.params {
    for pat in pats {
      params.push(walker.show(pat.ty));
      walker.pat(pat);
    }
  }
  walker.expr(&tir.body, 0, &tir.rels);
  for closure in tir.closures.values() {
    for pat in &closure.params {
      walker.pat(pat);
    }
    walker.expr(&closure.body, 1, &tir.rels);
  }
  let ret = walker.show(tir.body.ty);
  for (local, tir_local) in tir.locals.iter() {
    let ty = walker.show(tir_local.ty);
    walker.dump.type_census.add(&ty, structs);
    let features = TypeParser::parse(&ty, structs);
    walker.dump.locals.push(LocalDump { local: local.0, ty, features });
  }
  let (_, consts) = rels_dump(chart, &tir.rels);
  walker.dump.const_rels = consts;
  let signature = Signature {
    param_features: params.iter().map(|p| TypeParser::parse(p, structs)).collect(),
    ret_features: TypeParser::parse(&ret, structs),
    params,
    ret,
  };
  (walker.dump, signature)
}

// ---------------------------------------------------------------------------
// VIR

fn port_dump(
  chart: &Chart,
  types: &Types,
  structs: &StructContents,
  port: &Port,
  census: &mut TypeCensus,
) -> PortDump {
  let ty = types.show(chart, port.ty);
  census.add(&ty, structs);
  let kind = match &port.kind {
    PortKind::Nil => "nil".to_owned(),
    PortKind::Bool(b) => format!("bool:{b}"),
    PortKind::N32(n) => format!("n32:{n}"),
    PortKind::F32(f) => format!("f32:{f}"),
    PortKind::F64(f) => format!("f64:{f}"),
    PortKind::Nat(n) => format!("nat:{n:?}"),
    PortKind::Wire(_, wire) => format!("wire:{}", wire.0),
    PortKind::Error(_) => "error".to_owned(),
  };
  PortDump { kind, ty }
}

fn header_name(header: &Header) -> &'static str {
  match header {
    Header::Bare => "Bare",
    Header::Const(_) => "Const",
    Header::Fn(..) => "Fn",
    Header::Match(..) => "Match",
    Header::Closure(..) => "Closure",
    Header::Fork(..) => "Fork",
    Header::Drop => "Drop",
    Header::Entry(_) => "Entry",
  }
}

fn interface_kind_name(kind: &InterfaceKind) -> &'static str {
  match kind {
    InterfaceKind::Unconditional(_) => "Unconditional",
    InterfaceKind::Branch(..) => "Branch",
    InterfaceKind::Match(..) => "Match",
    InterfaceKind::Closure { .. } => "Closure",
    InterfaceKind::Inspect(_) => "Inspect",
  }
}

fn step_name_and_detail(chart: &Chart, vir: &Vir, step: &Step) -> (String, Option<String>) {
  match step {
    Step::Invoke(_, local, invocation) => {
      let inv = match invocation {
        Invocation::Barrier => "Barrier",
        Invocation::Read(_) => "Read",
        Invocation::Write(_) => "Write",
        Invocation::ReadBarrier(_) => "ReadBarrier",
        Invocation::BarrierWrite(_) => "BarrierWrite",
        Invocation::ReadWrite(..) => "ReadWrite",
      };
      (format!("Invoke:{inv}"), Some(format!("l{}", local.0)))
    }
    Step::Transfer(transfer) => ("Transfer".to_owned(), Some(format!("i{}", transfer.interface.0))),
    Step::Diverge(layer, transfer) => (
      "Diverge".to_owned(),
      Some(format!(
        "L{}{}",
        layer.0,
        transfer.as_ref().map(|t| format!(" -> i{}", t.interface.0)).unwrap_or_default()
      )),
    ),
    Step::Link(..) => ("Link".to_owned(), None),
    Step::Call(_, rel, ..) => {
      let (fn_id, impls) = &vir.rels.fns[*rel];
      ("Call".to_owned(), Some(format!("{}<{} impls>", fn_name(chart, *fn_id), impls.len())))
    }
    Step::Const(_, rel, _) => {
      let (const_id, impls) = &vir.rels.consts[*rel];
      ("Const".to_owned(), Some(format!("{}<{} impls>", const_name(chart, *const_id), impls.len())))
    }
    Step::Composite(..) => ("Composite".to_owned(), None),
    Step::Rewrap(..) => ("Rewrap".to_owned(), None),
    Step::Enum(enum_id, variant, ..) => (
      "Enum".to_owned(),
      Some(format!("{}::{}", chart.enums[*enum_id].name.0, chart.enums[*enum_id].variants[*variant].name.0)),
    ),
    Step::Union(union_id, variant, ..) => {
      ("Union".to_owned(), Some(format!("{}#{}", chart.unions[*union_id].name.0, variant.0)))
    }
    Step::Ref(..) => ("Ref".to_owned(), None),
    Step::List(..) => ("List".to_owned(), None),
    Step::String(_, s, parts) => ("String".to_owned(), Some(format!("{s:?}+{}", parts.len()))),
    Step::InlineIvy(_, _, net, _) => ("InlineIvy".to_owned(), Some(format!("{} nodes", net.nodes.len()))),
    Step::BoolNot(..) => ("BoolNot".to_owned(), None),
    Step::BoolAnd(..) => ("BoolAnd".to_owned(), None),
  }
}

fn step_span(step: &Step) -> Span {
  match step {
    Step::Invoke(span, ..) | Step::Call(span, ..) | Step::Const(span, ..) => *span,
    _ => step
      .ports()
      .find_map(|p| match p.kind {
        PortKind::Wire(span, _) => Some(span),
        _ => None,
      })
      .unwrap_or(Span::NONE),
  }
}

fn vir_dump(chart: &Chart, structs: &StructContents, lines: LineMap<'_>, vir: &Vir) -> VirDump {
  let mut census = TypeCensus::default();
  let mut step_kinds = BTreeMap::new();
  let mut header_kinds = BTreeMap::new();
  let mut interface_kinds = BTreeMap::new();
  let mut wires = 0;
  let mut ports = 0;
  let mut port_kinds = BTreeMap::new();

  let mut layer_depths: HashMap<usize, usize> = HashMap::new();
  let mut layers = Vec::new();
  for layer in vir.layers.values() {
    let depth = layer.parent.map(|p| layer_depths.get(&p.0).copied().unwrap_or(0) + 1).unwrap_or(0);
    layer_depths.insert(layer.id.0, depth);
    layers.push(LayerDump {
      id: layer.id.0,
      parent: layer.parent.map(|p| p.0),
      depth,
      stages: layer.stages.iter().map(|s| s.0).collect(),
    });
  }
  let layer_depth = layers.iter().map(|l| l.depth).max().unwrap_or(0);

  let interfaces = vir
    .interfaces
    .values()
    .map(|interface: &Interface| {
      *interface_kinds.entry(interface_kind_name(&interface.kind).to_owned()).or_default() += 1;
      InterfaceDump {
        id: interface.id.0,
        layer: interface.layer.0,
        kind: interface_kind_name(&interface.kind).to_owned(),
        stages: interface.kind.stages().map(|s| s.0).collect(),
        incoming: interface.incoming,
        inline: interface.inline(),
        interior: interface.interior.map(|e| e.0),
        exterior: interface.exterior.map(|e| e.0),
        wires: interface.wires.iter().map(|(l, (a, b, c))| (l.0, [*a, *b, *c])).collect(),
      }
    })
    .collect();

  let mut stages = Vec::new();
  for stage in vir.stages.values() {
    let stage: &Stage = stage;
    *header_kinds.entry(header_name(&stage.header).to_owned()).or_default() += 1;
    let header_ports: Vec<PortDump> =
      stage.header.ports().map(|p| port_dump(chart, &vir.types, structs, p, &mut census)).collect();
    ports += header_ports.len();
    let mut steps = Vec::new();
    for step in &stage.steps {
      let (kind, detail) = step_name_and_detail(chart, vir, step);
      *step_kinds.entry(kind.clone()).or_default() += 1;
      let step_ports: Vec<PortDump> =
        step.ports().map(|p| port_dump(chart, &vir.types, structs, p, &mut census)).collect();
      ports += step_ports.len();
      for p in &step_ports {
        *port_kinds.entry(p.kind.split(':').next().unwrap_or("").to_owned()).or_default() += 1;
      }
      steps.push(StepDump { kind, detail, line: lines.line(step_span(step)), ports: step_ports });
    }
    for p in &header_ports {
      *port_kinds.entry(p.kind.split(':').next().unwrap_or("").to_owned()).or_default() += 1;
    }
    let transfer = stage.transfer.as_ref().map(|t| TransferDump {
      interface: t.interface.0,
      data: t.data.as_ref().map(|p| port_dump(chart, &vir.types, structs, p, &mut census)),
    });
    wires += stage.wires.count();
    stages.push(StageDump {
      id: stage.id.0,
      line: lines.line(stage.span),
      layer: stage.layer.0,
      interface: stage.interface.0,
      header: header_name(&stage.header).to_owned(),
      header_ports,
      declarations: stage.declarations.iter().map(|l| l.0).collect(),
      steps,
      transfer,
      wires: stage.wires.count(),
    });
  }

  let locals = vir
    .locals
    .iter()
    .map(|(local, vl)| {
      let ty = vir.types.show(chart, vl.ty);
      census.add(&ty, structs);
      VirLocalDump {
        local: local.0,
        ty,
        inverted: vl.inv.0,
        fork: vl.fork.map(|rel| fn_name(chart, vir.rels.fns[rel].0)),
        drop: vl.drop.map(|rel| fn_name(chart, vir.rels.fns[rel].0)),
        self_inverse: vl.self_inverse,
      }
    })
    .collect();

  let (fn_rels, const_rels) = rels_dump(chart, &vir.rels);
  VirDump {
    layers,
    layer_depth,
    interfaces,
    stages,
    locals,
    closures: vir.closures.len(),
    fn_rels,
    const_rels,
    step_kinds,
    header_kinds,
    interface_kinds,
    wires,
    ports,
    port_kinds,
    port_type_census: census,
  }
}

// ---------------------------------------------------------------------------
// Driver

struct CaptureDistilled<'a> {
  distilled: &'a mut HashMap<usize, Vir>,
}

impl Hooks for CaptureDistilled<'_> {
  fn distill(&mut self, fragment_id: FragmentId, vir: &mut Vir) {
    self.distilled.insert(fragment_id.0, vir.clone());
  }
}

fn merge_counts(into: &mut BTreeMap<String, usize>, from: &BTreeMap<String, usize>) {
  for (k, v) in from {
    *into.entry(k.clone()).or_default() += v;
  }
}

fn main() {
  let options = parse_options();
  let mut compiler = Compiler::new(false, options.main_path.clone(), options.config.clone());
  let main_name;
  {
    let mut loader = Loader::new(&mut compiler, RealFS, None);
    if !options.no_root {
      loader.load_mod(Ident("root".to_owned()), options.root.clone());
    }
    let name = RealFS::detect_name(&options.main).unwrap_or_else(|| {
      eprintln!("cannot derive a module name from {}", options.main.display());
      exit(2)
    });
    loader.load_main_mod(name.clone(), options.main.clone());
    main_name = name.0;
  }
  let main_prefix = format!("#{main_name}::");

  let mut distilled = HashMap::new();
  let ok = compiler.check(CaptureDistilled { distilled: &mut distilled }).is_ok();

  let mut errors = Vec::new();
  for diag in compiler.format_diags() {
    let text: String = diag.iter().map(|span| span.content.as_ref()).collect::<Vec<&str>>().join("");
    if text.contains("error") {
      errors.push(text);
    }
  }
  if !ok {
    for diag in compiler.format_diags() {
      let text: String = diag.iter().map(|span| span.content.as_ref()).collect::<Vec<&str>>().join("");
      eprintln!("{text}");
    }
  }

  let chart = &compiler.chart;
  let mut totals = Totals::default();
  let main_display = format!("{main_name}.vi");
  let main_file = compiler
    .files
    .iter()
    .find(|(_, info)| info.name == main_display || info.name.ends_with(&format!("/{main_display}")))
    .map(|(id, _)| id);
  let lines = LineMap { file: main_file, files: &compiler.files };

  // Struct declarations: content types are rendered from the struct
  // signatures so nominal user types can be expanded structurally.
  let mut struct_contents: StructContents = HashMap::new();
  let mut struct_rows = Vec::new();
  for (struct_id, sig) in compiler.sigs.structs.iter() {
    let def = &chart.structs[struct_id];
    let content = sig.types.show(chart, sig.inner.data);
    struct_contents.insert(def.name.0.clone(), content.clone());
    struct_rows.push((struct_id, def, content));
  }
  let mut structs = Vec::new();
  for (struct_id, def, content) in struct_rows {
    let path = &chart.defs[def.def].path;
    if !options.all_fragments && !path.starts_with(&main_prefix) {
      continue;
    }
    let features = TypeParser::parse(&content, &struct_contents);
    totals.struct_max_expanded_depth = totals.struct_max_expanded_depth.max(features.expanded_depth);
    totals.struct_max_expanded_width =
      totals.struct_max_expanded_width.max(features.expanded_max_width);
    let type_params = match &chart.generics[def.generics].kind {
      GenericsKind::Explicit { types, .. } => types.iter().map(|p| p.name.0.clone()).collect(),
      _ => Vec::new(),
    };
    structs.push(StructDump {
      id: struct_id.0,
      name: def.name.0.clone(),
      path: path.clone(),
      type_params,
      self_dual: def.self_dual,
      content,
      features,
    });
  }

  let mut fragments = Vec::new();
  for (fragment_id, fragment) in compiler.fragments.iter() {
    let fragment: &Fragment = fragment;
    if !options.all_fragments
      && !(fragment.path.starts_with(&main_prefix) || fragment.path == format!("#{main_name}"))
    {
      continue;
    }
    let (tir, signature) = tir_dump(chart, &struct_contents, lines, &fragment.tir);
    let vir_final =
      compiler.vir.get(fragment_id).map(|vir| vir_dump(chart, &struct_contents, lines, vir));
    let vir_distilled =
      distilled.get(&fragment_id.0).map(|vir| vir_dump(chart, &struct_contents, lines, vir));
    let Some(vir_final) = vir_final else { continue };
    let (file, line) = span_location(&compiler.files, fragment.tir.span);
    let type_params = match &chart.generics[fragment.generics].kind {
      GenericsKind::Explicit { types, .. } => types.iter().map(|p| p.name.0.clone()).collect(),
      _ => Vec::new(),
    };

    totals.fragments += 1;
    totals.tir_exprs += tir.expr_count;
    totals.tir_pats += tir.pat_count;
    totals.tir_locals += tir.locals.len();
    totals.tir_calls += tir.calls.len();
    merge_counts(&mut totals.expr_kinds, &tir.expr_kinds);
    if let Some(d) = &vir_distilled {
      totals.distilled_stages += d.stages.len();
      totals.distilled_steps += d.stages.iter().map(|s| s.steps.len()).sum::<usize>();
      totals.distilled_interfaces += d.interfaces.len();
      totals.distilled_layers += d.layers.len();
      totals.distilled_max_layer_depth = totals.distilled_max_layer_depth.max(d.layer_depth);
      merge_counts(&mut totals.distilled_step_kinds, &d.step_kinds);
      merge_counts(&mut totals.distilled_interface_kinds, &d.interface_kinds);
    }
    totals.final_stages += vir_final.stages.len();
    totals.final_steps += vir_final.stages.iter().map(|s| s.steps.len()).sum::<usize>();
    totals.final_interfaces += vir_final.interfaces.len();
    totals.final_layers += vir_final.layers.len();
    totals.final_wires += vir_final.wires;
    merge_counts(&mut totals.final_step_kinds, &vir_final.step_kinds);
    merge_counts(&mut totals.final_interface_kinds, &vir_final.interface_kinds);
    merge_counts(&mut totals.type_constructors, &tir.type_census.constructors);
    totals.max_type_depth = totals.max_type_depth.max(tir.type_census.max_depth);
    merge_counts(&mut totals.expanded_type_constructors, &tir.type_census.expanded_constructors);
    totals.expanded_max_type_depth =
      totals.expanded_max_type_depth.max(tir.type_census.expanded_max_depth);
    totals.expanded_max_type_width =
      totals.expanded_max_type_width.max(tir.type_census.expanded_max_width);

    fragments.push(FragmentDump {
      id: fragment_id.0,
      path: fragment.path.clone(),
      file,
      line,
      impl_params: fragment.impl_params,
      frameless: fragment.frameless,
      type_params,
      signature,
      tir,
      vir_distilled,
      vir_final,
    });
  }

  let dump = Dump {
    vine_root: options.root.display().to_string(),
    main: options.main.display().to_string(),
    ok,
    errors,
    warnings: compiler.diags.warnings.len(),
    fragment_total: compiler.fragments.len(),
    fragment_scope: if options.all_fragments { "all".to_owned() } else { main_prefix.clone() },
    structs,
    chart: ChartSummary {
      defs: chart.defs.len(),
      concrete_fns: chart.concrete_fns.len(),
      concrete_consts: chart.concrete_consts.len(),
      structs: chart.structs.len(),
      enums: chart.enums.len(),
      unions: chart.unions.len(),
      traits: chart.traits.len(),
      impls: chart.impls.len(),
      opaque_types: chart.opaque_types.len(),
      type_aliases: chart.type_aliases.len(),
    },
    fragments,
    totals,
  };

  let json = serde_json::to_string_pretty(&dump).expect("serialize dump");
  match &options.out {
    Some(path) => fs::write(path, json).unwrap_or_else(|e| {
      eprintln!("cannot write {}: {e}", path.display());
      exit(1)
    }),
    None => println!("{json}"),
  }
  if !ok {
    exit(1);
  }
}
