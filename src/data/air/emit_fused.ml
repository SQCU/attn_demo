(* Algebraic Tile-DAG -> Fused Apple AIR 2.8 / LLVM 14.0.6 Bitcode & MTLB Emitter. Zero C/C++. *)
let m32 x = x land 0xFFFFFFFF and rotr x n = ((x lsr n) lor (x lsl (32 - n))) land 0xFFFFFFFF
let k_sha = [| 0x428a2f98;0x71374491;0xb5c0fbcf;0xe9b5dba5;0x3956c25b;0x59f111f1;0x923f82a4;0xab1c5ed5;0xd807aa98;0x12835b01;0x243185be;0x550c7dc3;0x72be5d74;0x80deb1fe;0x9bdc06a7;0xc19bf174;0xe49b69c1;0xefbe4786;0x0fc19dc6;0x240ca1cc;0x2de92c6f;0x4a7484aa;0x5cb0a9dc;0x76f988da;0x983e5152;0xa831c66d;0xb00327c8;0xbf597fc7;0xc6e00bf3;0xd5a79147;0x06ca6351;0x14292967;0x27b70a85;0x2e1b2138;0x4d2c6dfc;0x53380d13;0x650a7354;0x766a0abb;0x81c2c92e;0x92722c85;0xa2bfe8a1;0xa81a664b;0xc24b8b70;0xc76c51a3;0xd192e819;0xd6990624;0xf40e3585;0x106aa070;0x19a4c116;0x1e376c08;0x2748774c;0x34b0bcb5;0x391c0cb3;0x4ed8aa4a;0x5b9cca4f;0x682e6ff3;0x748f82ee;0x78a5636f;0x84c87814;0x8cc70208;0x90befffa;0xa4506ceb;0xbef9a3f7;0xc67178f2 |]
let sha256 msg =
  let n = Bytes.length msg in let pad = ((56 - ((n + 1) mod 64)) + 64) mod 64 in let b = Bytes.make (n + 1 + pad + 8) '\x00' and bits = n * 8 in
  Bytes.blit msg 0 b 0 n; Bytes.set_uint8 b n 0x80; for i = 0 to 7 do Bytes.set_uint8 b (Bytes.length b - 1 - i) ((bits lsr (i * 8)) land 255) done;
  let h = [|0x6a09e667;0xbb67ae85;0x3c6ef372;0xa54ff53a;0x510e527f;0x9b05688c;0x1f83d9ab;0x5be0cd19|] and w = Array.make 64 0 in
  for off = 0 to (Bytes.length b / 64) - 1 do let bs = off * 64 in
    for i = 0 to 15 do w.(i) <- (Bytes.get_uint8 b (bs+i*4) lsl 24) lor (Bytes.get_uint8 b (bs+i*4+1) lsl 16) lor (Bytes.get_uint8 b (bs+i*4+2) lsl 8) lor Bytes.get_uint8 b (bs+i*4+3) done;
    for i = 16 to 63 do let x, y = w.(i-15), w.(i-2) in w.(i) <- m32 (w.(i-16) + (rotr x 7 lxor rotr x 18 lxor (x lsr 3)) + w.(i-7) + (rotr y 17 lxor rotr y 19 lxor (y lsr 10))) done;
    let st = Array.copy h in for i = 0 to 63 do let a,bv,c,d,e,f,g,hv = st.(0),st.(1),st.(2),st.(3),st.(4),st.(5),st.(6),st.(7) in
      let t1 = m32 (hv + (rotr e 6 lxor rotr e 11 lxor rotr e 25) + ((e land f) lxor ((lnot e land 0xFFFFFFFF) land g)) + k_sha.(i) + w.(i)) in
      let t2 = m32 ((rotr a 2 lxor rotr a 13 lxor rotr a 22) + ((a land bv) lxor (a land c) lxor (bv land c))) in
      st.(7)<-g; st.(6)<-f; st.(5)<-e; st.(4)<-m32(d+t1); st.(3)<-c; st.(2)<-bv; st.(1)<-a; st.(0)<-m32(t1+t2) done;
    for i = 0 to 7 do h.(i) <- m32 (h.(i) + st.(i)) done done;
  let out = Bytes.create 32 in for i = 0 to 7 do for j = 0 to 3 do Bytes.set_uint8 out (i*4+j) ((h.(i) lsr (24 - j*8)) land 255) done done; out
type bw = { mutable buf: Bytes.t; mutable bit: int; mutable w: int; mutable stk: (int * int) list }
let mk_bw () = { buf = Bytes.make 262144 '\x00'; bit = 0; w = 2; stk = [] }
let ensure bw nb = let need = (bw.bit + nb + 7) lsr 3 in if need > Bytes.length bw.buf then (let nb_b = Bytes.make (max (Bytes.length bw.buf * 2) (need + 4096)) '\x00' in Bytes.blit bw.buf 0 nb_b 0 ((bw.bit + 7) lsr 3); bw.buf <- nb_b)
let emit bw v nb = ensure bw nb; let v = ref (if nb >= 32 then v land 0xFFFFFFFF else v land ((1 lsl nb) - 1)) and rem = ref nb in
  while !rem > 0 do let bi = bw.bit lsr 3 and bo = bw.bit land 7 in let tk = min (8 - bo) !rem in if bo = 0 then Bytes.set_uint8 bw.buf bi 0;
    Bytes.set_uint8 bw.buf bi (Bytes.get_uint8 bw.buf bi lor ((!v land ((1 lsl tk) - 1)) lsl bo)); v := !v lsr tk; bw.bit <- bw.bit + tk; rem := !rem - tk done
let vbr bw (v : int64) width = let sh = width - 1 in let mask = Int64.(sub (shift_left 1L sh) 1L) and cont = Int64.shift_left 1L sh and cur = ref v in
  while Int64.shift_right_logical !cur sh <> 0L do emit bw Int64.(to_int (logor (logand !cur mask) cont)) width; cur := Int64.shift_right_logical !cur sh done;
  emit bw Int64.(to_int (logand !cur mask)) width
let vbr_i bw v w = vbr bw (Int64.of_int v) w and align32 bw = let r = bw.bit land 31 in if r <> 0 then emit bw 0 (32 - r)
let patch32 bw bpos v = let bi = bpos lsr 3 and bo = bpos land 7 and x = Int64.(shift_left (logand (of_int v) 0xFFFFFFFFL) (bpos land 7)) in
  for j = 0 to ((bo + 31) lsr 3) do Bytes.set_uint8 bw.buf (bi + j) (Bytes.get_uint8 bw.buf (bi + j) lor Int64.(to_int (logand (shift_right_logical x (8*j)) 255L))) done
let enter_blk bw id nw = emit bw 1 bw.w; vbr_i bw id 8; vbr_i bw nw 4; align32 bw; bw.stk <- (bw.w, bw.bit) :: bw.stk; bw.w <- nw; emit bw 0 32
let exit_blk bw = emit bw 0 bw.w; align32 bw; match bw.stk with (pw, pbit) :: tl -> bw.stk <- tl; patch32 bw pbit ((bw.bit - pbit - 32) lsr 5); bw.w <- pw | [] -> failwith "stk"
let rec64 bw code ops = emit bw 3 bw.w; vbr_i bw code 6; vbr_i bw (List.length ops) 6; List.iter (fun x -> vbr bw x 6) ops
let reci bw code ops = rec64 bw code (List.map Int64.of_int ops) and srec bw code s = emit bw 3 bw.w; vbr_i bw code 6; vbr_i bw (String.length s) 6; String.iter (fun c -> vbr_i bw (Char.code c) 6) s
let raw_str bw s = let l = String.length s in ensure bw (l * 8); Bytes.blit_string s 0 bw.buf (bw.bit lsr 3) l; bw.bit <- bw.bit + (l lsl 3)
let zz64 x = if x >= 0L then Int64.shift_left x 1 else Int64.(logor (shift_left (add (neg (add x 1L)) 1L) 1) 1L)
let sconst64 bw v = if v = 0L then reci bw 2 [] else rec64 bw 4 [zz64 v] and vbr6_bits x = let c = ref 1 and v = ref x in while !v lsr 5 <> 0 do incr c; v := !v lsr 5 done; !c * 6
let ty_void, ty_i1, ty_i8, ty_i16, ty_i32, ty_i64, ty_gi8, ty_gi16, ty_gi32, ty_gi64, ty_p3i8, ty_p3i32, ty_p3i64, ty_sm5120, ty_p3sm, ty_base = 0,1,2,3,4,5,7,8,9,10,11,12,13,14,15,16
type vref = { kind: int; idx: int; ty: int }
type opnd = Lit of int | Rel of vref | Dest of int | Incom of vref | Callee of int | Sig of int
type inst = { opc: int; rty: int; mutable ops: opnd array }
type fn = { name: string; buf_tys: int array; n_ro: int; threads: int; mutable sm_bytes: int; mutable sm_cidx: int; mutable intrs: (string * int * int array) list;
  mutable consts: (int * int64 * bool) list; mutable n_bb: int; mutable cur_bb: int; mutable cur_pos: int; bb_ord: int array; mutable insts: inst list; mutable n_regs: int; reg_inst: inst option array }
let mk_fn name buf_tys n_ro threads = { name; buf_tys = Array.of_list buf_tys; n_ro; threads; sm_bytes = 0; sm_cidx = 0; intrs = []; consts = [];
  n_bb = 1; cur_bb = 0; cur_pos = 0; bb_ord = Array.make 512 0; insts = []; n_regs = 0; reg_inst = Array.make 16384 None }
let arg f i = { kind = 3; idx = i; ty = (if i < Array.length f.buf_tys then f.buf_tys.(i) else ty_i32) }
let gid f = arg f (Array.length f.buf_tys) and tgid f = arg f (Array.length f.buf_tys + 1) and tid f = arg f (Array.length f.buf_tys + 2)
let c64 f ty bits undef = let rec find i = function [] -> f.consts <- f.consts @ [(ty, bits, undef)]; { kind = 2; idx = i; ty }
  | (t, b, u) :: _ when t = ty && u = undef && (undef || b = bits) -> { kind = 2; idx = i; ty } | _ :: tl -> find (i + 1) tl in find 0 f.consts
let i1 f b = c64 f ty_i1 (if b then -1L else 0L) false and i32 f x = c64 f ty_i32 (Int64.of_int32 (Int32.of_int x)) false and i64 f x = c64 f ty_i64 x false
let emit_i f opc rty ops = let ins = { opc; rty; ops = Array.of_list ops } in f.insts <- ins :: f.insts;
  if rty <> ty_void then (let r = f.n_regs in f.reg_inst.(r) <- Some ins; f.n_regs <- r + 1; { kind = 4; idx = r; ty = rty }) else { kind = 4; idx = 0; ty = ty_void }
let same f a b = if a.ty <> b.ty then failwith (Printf.sprintf "%s: ty %d != %d" f.name a.ty b.ty)
let bin f op a b = same f a b; emit_i f 2 a.ty [Rel a; Rel b; Lit op] and cmp f p a b = same f a b; emit_i f 28 ty_i1 [Rel a; Rel b; Lit p]
let sel f c a b = if c.ty <> ty_i1 then failwith "sel"; same f a b; emit_i f 29 a.ty [Rel a; Rel b; Rel c] and cast f cop dty x = if x.ty = dty then x else emit_i f 3 dty [Rel x; Lit dty; Lit cop]
let ety p = if p=ty_gi8||p=ty_p3i8 then ty_i8 else if p=ty_gi16 then ty_i16 else if p=ty_gi32||p=ty_p3i32 then ty_i32 else ty_i64
let aln t = if t=ty_i8 then 1 else if t=ty_i16 then 2 else if t=ty_i32 then 3 else 4
let gep f ptr idx = emit_i f 43 ptr.ty [Lit 0; Lit (ety ptr.ty); Rel ptr; Rel (if idx.ty = ty_i64 then idx else cast f 2 ty_i64 idx)]
let ld f ptr idx = let e = ety ptr.ty in emit_i f 20 e [Rel (gep f ptr idx); Lit e; Lit (aln e); Lit 0]
let st f ptr idx v = let e = ety ptr.ty in if v.ty <> e then failwith "st"; ignore (emit_i f 44 ty_void [Rel (gep f ptr idx); Rel v; Lit (aln e); Lit 0])
let ld8u f p i = cast f 1 ty_i32 (ld f p i) and st8 f p i v = st f p i (cast f 0 ty_i8 v) and ld16u f p i = bin f 11 (cast f 1 ty_i32 (ld f p i)) (bin f 7 (cast f 1 ty_i32 (ld f p (bin f 0 i (i32 f 1)))) (i32 f 8))
let ld24u f p i = bin f 11 (ld16u f p i) (bin f 7 (ld8u f p (bin f 0 i (i32 f 2))) (i32 f 16))
let tg_sm f nb dty = if f.sm_bytes = 0 then (f.sm_bytes <- nb; f.sm_cidx <- (c64 f ty_sm5120 0L true).idx);
  cast f 11 dty (emit_i f 43 ty_p3i8 [Lit 0; Lit ty_sm5120; Rel { kind = 0; idx = 0; ty = ty_p3sm }; Rel (i32 f 0); Rel (i32 f 0)])
let call_intr f name rty args =
  let rec find i = function [] -> f.intrs <- f.intrs @ [(name, rty, Array.of_list (List.map (fun v -> v.ty) args))]; i | (n, _, _) :: _ when n = name -> i | _ :: tl -> find (i + 1) tl in
  let id = find 0 f.intrs in emit_i f 34 rty ([Lit 0; Lit (1 lsl 15); Sig id; Callee id] @ List.map (fun v -> Rel v) args)
let wg_barrier f flg = ignore (call_intr f "air.wg.barrier" ty_void [i32 f flg; i32 f 1])
let simd_or f x = call_intr f "air.simd_or.u.i32" ty_i32 [x] and simd_max f x = call_intr f "air.simd_max.u.i32" ty_i32 [x]
let simd_min f x = bin f 12 (i32 f (-1)) (simd_max f (bin f 12 (i32 f (-1)) x))
let simd_sum f x = call_intr f "air.simd_sum.u.i32" ty_i32 [x] and simd_excl f x = call_intr f "air.simd_prefix_exclusive_sum.u.i32" ty_i32 [x]
let pop64 f x = cast f 0 ty_i32 (call_intr f "air.popcount.i64" ty_i64 [x]) and atomic_add f p i v = call_intr f "air.atomic.global.add.u.i32" ty_i32 [gep f p i; v; i32 f 0; i32 f 2; i1 f true]
let new_bb f = let b = f.n_bb in f.n_bb <- b + 1; b and enter_bb f b = f.cur_bb <- b; f.cur_pos <- f.cur_pos + 1; f.bb_ord.(b) <- f.cur_pos
let br f b = ignore (emit_i f 11 ty_void [Dest b]) and cbr f c bt bf = ignore (emit_i f 11 ty_void [Dest bt; Dest bf; Rel c])
let if_ f cond body = let bt = new_bb f and bm = new_bb f in cbr f cond bt bm; enter_bb f bt; body (); br f bm; enter_bb f bm
let ifelse_l f cond tf ef =
  let bt = new_bb f and bf = new_bb f and bm = new_bb f in cbr f cond bt bf; enter_bb f bt; let vt = tf () in let et = f.cur_bb in br f bm;
  enter_bb f bf; let vf = ef () in let efb = f.cur_bb in br f bm; enter_bb f bm; List.map2 (fun a b -> same f a b; emit_i f 16 a.ty [Lit a.ty; Incom a; Dest et; Incom b; Dest efb]) vt vf
let ifelse f c t e = List.hd (ifelse_l f c (fun () -> [t ()]) (fun () -> [e ()]))
let while_ f inits cond_fn body_fn =
  let bh = new_bb f and bb = new_bb f and bx = new_bb f and p0 = f.cur_bb in br f bh; enter_bb f bh;
  let phis = List.map (fun v -> emit_i f 16 v.ty [Lit v.ty; Incom v; Dest p0; Incom v; Dest p0]) inits in
  cbr f (cond_fn phis) bb bx; enter_bb f bb; let nxts = body_fn phis in let p1 = f.cur_bb in
  List.iter2 (fun ph nx -> same f ph nx; match f.reg_inst.(ph.idx) with Some ins -> ins.ops.(3)<-Incom nx; ins.ops.(4)<-Dest p1 | None->()) phis nxts; br f bh; enter_bb f bx; phis
(* Generic Kogge-Stone associative scan combinator over arbitrary SRAM monoid *)
let assoc_scan_sm f sm lane op x = List.fold_left (fun cur d -> st f sm lane cur; wg_barrier f 2; let v = ifelse f (cmp f 35 lane (i32 f d)) (fun () -> op (ld f sm (bin f 1 lane (i32 f d))) cur) (fun () -> cur) in wg_barrier f 2; v) x [1;2;4;8;16]
let with_ops name tys n_ro th body =
  let f = mk_fn name tys n_ro th in let (!%) = i32 f and (!%%) = i64 f and u64 = cast f 1 ty_i64 and (+:) = bin f 0 and (-:) = bin f 1 and ( *: ) = bin f 2 and (/:) = bin f 3 and (%:) = bin f 5 in
  let (<<:) = bin f 7 and (>>:) = bin f 8 and (>>~) = bin f 9 and (&:) = bin f 10 and (|:) = bin f 11 and (^:) = bin f 12 and (==:) = cmp f 32 and (<>:) = cmp f 33 and (>:) = cmp f 34 and (>=:) = cmp f 35 and (<:) = cmp f 36 and (<=:) = cmp f 37 in
  let smix x = let u = (x +: !%%0x9E3779B97F4A7C15L) in let u = (u ^: (u >>: !%%30L)) *: !%%0xBF58476D1CE4E5B9L in let u = (u ^: (u >>: !%%27L)) *: !%%0x94D049BB133111EBL in u ^: (u >>: !%%31L) in
  let sc_bef h ph sp dp = let s = smix (h ^: ((u64 ph <<: !%%40L) ^: ((u64 sp <<: !%%32L) ^: u64 dp))) in cast f 0 ty_i16 ((s ^: (s >>: !%%16L)) ^: ((s >>: !%%32L) ^: (s >>: !%%48L))) in
  let sc_chd h m d = smix (h ^: ((u64 m <<: !%%8L) ^: u64 d)) and sc_spc h sp = smix (h ^: ((u64 sp <<: !%%16L) ^: !%%0x53504543L)) in
  body f (!%) (!%%) u64 (+:) (-:) ( *: ) (/:) (%:) (<<:) (>>:) (>>~) (&:) (|:) (^:) (==:) (<>:) (>:) (>=:) (<:) (<=:) smix sc_bef sc_chd sc_spc; ignore (emit_i f 10 ty_void []); f
let build_round_reset () = with_ops "round_reset" [ty_gi32; ty_gi32; ty_gi32] 0 32 (fun f (!%) _ _ _ _ _ _ _ _ _ _ _ _ _ (==:) _ _ _ (<:) _ _ _ _ _ ->
  let tout, eq, sq = arg f 0, arg f 1, arg f 2 and lane = tid f in if_ f (lane <: !%8) (fun () -> st f sq lane !%0);
  if_ f (lane ==: !%0) (fun () -> List.iteri (fun i v -> st f tout !%i v) [!%0;!%0;!%1;!%1]; List.iteri (fun i v -> st f eq !%i v) [!%0;!%0;!%0]))
let build_gif_scan () =
  with_ops "gif_scan" [ty_gi8; ty_gi32; ty_gi32; ty_gi32] 2 64 (fun f (!%) _ _ (+:) _ ( *: ) (/:) (%:) (<<:) (>>:) _ (&:) (|:) _ (==:) (<>:) _ _ (<:) (<=:) _ _ _ _ ->
    let raw, streams, counts, ft = arg f 0, arg f 1, arg f 2, arg f 3 in let s = gid f and ns = ld f ft !%0 and toff = ld f ft !%1 and pass = ld f ft !%2 in
    if_ f (s <: ns) (fun () ->
      let s4 = s <<: !%2 and s8 = s <<: !%3 in let roff = ld f streams s4 in let rend = roff +: ld f streams (s4 +: !%1) in
      let cw, ch, gp = ld16u f raw (roff +: !%6), ld16u f raw (roff +: !%8), ld8u f raw (roff +: !%10) in
      let gcnt = sel f ((gp &: !%128) <>: !%0) (!%2 <<: (gp &: !%7)) !%0 and goff = roff +: !%13 and tw = (cw +: !%31) >>: !%5 and th = (ch +: !%31) >>: !%5 in
      let ntiles = tw *: th and fbase = ld f counts (s8 +: !%4) and kbase = ld f counts (s8 +: !%5) and pbase = ld f counts (s8 +: !%6) and nfs = ld f counts s8 in
      if_ f (pass ==: !%1) (fun () -> ignore (while_ f [!%0] (fun l -> List.hd l <: ntiles) (fun l ->
        let ti = List.hd l in let tb = toff +: ((kbase +: ti) <<: !%3) in List.iteri (fun k v -> st f ft (tb +: !%k) v) [s; ti; ti %: tw; ti /: tw; cw; ch; fbase; nfs]; [ti +: !%1])));
      let skip q0 = List.hd (while_ f [q0] (fun l -> let q = List.hd l in ifelse f (q <: rend) (fun () -> ld8u f raw q <>: !%0) (fun () -> i1 f false)) (fun l -> let q = List.hd l in [q +: !%1 +: ld8u f raw q])) +: !%1 in
      let res = while_ f [goff +: (gcnt *: !%3); !%0; !%0; !%0; !%0; !%0; !%0] (fun l -> (List.hd l <: rend) &: (List.nth l 6 ==: !%0))
        (fun l -> match l with [p; fi; gpck; gtr; gdel; pcur; _] ->
          let tag = ld8u f raw p in let is_ext = (tag ==: !%0x21) &: ((p +: !%2) <: rend) and is_img = (tag ==: !%0x2C) &: ((p +: !%10) <=: rend) in
          let fpix = ifelse f is_img (fun () -> let fw, fh = ld16u f raw (p +: !%5), ld16u f raw (p +: !%7) in (((fw *: fh) +: !%1) >>: !%1) <<: !%1) (fun () -> !%0) in
          if_ f (is_img &: (pass ==: !%1)) (fun () ->
            let fx, fy, fw, fh, ip = ld16u f raw (p +: !%1), ld16u f raw (p +: !%3), ld16u f raw (p +: !%5), ld16u f raw (p +: !%7), ld8u f raw (p +: !%9) in
            let hl = (ip &: !%128) <>: !%0 in let lc = sel f hl (!%2 <<: (ip &: !%7)) !%0 in let loff = p +: !%10 +: (lc *: !%3) and fb = !%16 +: ((fbase +: fi) *: !%12) in
            let m6 = sel f hl lc gcnt |: (gtr <<: !%16) |: ((gpck &: !%1) <<: !%24) |: (((gpck >>: !%2) &: !%7) <<: !%25) |: (((ip >>: !%6) &: !%1) <<: !%28) in
            List.iteri (fun k v -> st f ft (fb +: !%k) v) [s; fi; cw |: (ch <<: !%16); fx |: (fy <<: !%16); fw |: (fh <<: !%16); sel f hl (p +: !%10) goff; m6; loff; skip (loff +: !%1); pbase +: pcur; gdel; ntiles]);
          let is_gce = ifelse f is_ext (fun () -> (ld8u f raw (p +: !%1) ==: !%0xF9) &: ((p +: !%7) <=: rend)) (fun () -> i1 f false) in
          let g3 = ifelse_l f is_gce (fun () -> [ld8u f raw (p +: !%3); ld8u f raw (p +: !%6); ld16u f raw (p +: !%4)]) (fun () -> [sel f is_img !%0 gpck; sel f is_img !%0 gtr; sel f is_img !%0 gdel]) in
          let np = ifelse f is_ext (fun () -> skip (p +: !%2)) (fun () -> ifelse f is_img (fun () -> let ip = ld8u f raw (p +: !%9) in skip (p +: !%11 +: (sel f ((ip &: !%128) <>: !%0) (!%2 <<: (ip &: !%7)) !%0 *: !%3))) (fun () -> p +: !%1)) in
          [np; sel f is_img (fi +: !%1) fi; List.nth g3 0; List.nth g3 1; List.nth g3 2; pcur +: fpix; sel f (is_ext |: is_img |: (tag ==: !%0)) !%0 !%1] | _ -> failwith "w") in
      let nf, psum = List.nth res 1, List.nth res 5 in if_ f (pass ==: !%0) (fun () -> List.iteri (fun k v -> st f counts (s8 +: !%k) v) [nf; ntiles; psum; nf *: ntiles])))
let build_scan_counts () = with_ops "scan_counts" [ty_gi32; ty_gi32; ty_gi32] 0 32 (fun f (!%) _ _ (+:) _ ( *: ) _ _ (<<:) _ _ _ _ _ (==:) _ _ _ (<:) _ _ _ _ _ ->
  let counts, ft, ind = arg f 0, arg f 1, arg f 2 and sm = tg_sm f 128 ty_p3i32 and lane = tid f in let id_v = assoc_scan_sm f sm lane (+:) !%0 in
  if_ f (gid f ==: !%0) (fun () -> let ns = ld f ft !%0 +: id_v in
    let tot = while_ f [!%0; !%0; !%0; !%0; !%0] (fun l -> List.hd l <: ns) (fun l -> match l with [s; fa; ka; pa; sa] ->
      let b = s <<: !%3 in List.iteri (fun k v -> st f counts (b +: !%(4 + k)) v) [fa; ka; pa; sa]; [s +: !%1; fa +: ld f counts b; ka +: ld f counts (b +: !%1); pa +: ld f counts (b +: !%2); sa +: ld f counts (b +: !%3)] | _ -> failwith "s") in
    let tb = ns <<: !%3 and ftot = List.nth tot 1 and ktot = List.nth tot 2 in for k = 0 to 3 do st f counts (tb +: !%k) (List.nth tot (k + 1)) done;
    st f ft !%1 (!%16 +: (ftot *: !%12)); st f ft !%2 !%1; st f ft !%3 ftot; List.iteri (fun i v -> st f ind !%i v) [ftot; !%1; !%1; ktot; !%1; !%1]))
let build_lzw_deframe () = with_ops "lzw_deframe" [ty_gi8; ty_gi32; ty_gi8; ty_gi32] 2 32 (fun f (!%) _ _ (+:) (-:) ( *: ) _ _ (<<:) (>>:) _ (&:) (|:) _ (==:) (<>:) (>:) (>=:) (<:) (<=:) _ _ _ _ ->
  let raw, ft, pay, eq = arg f 0, arg f 1, arg f 2, arg f 3 in let sm = tg_sm f 2048 ty_p3i32 and fid = tgid f and lane = tid f in
  let fb = !%16 +: (fid *: !%12) in let fwh, loff, lend, pbase = ld f ft (fb +: !%4), ld f ft (fb +: !%7), ld f ft (fb +: !%8), ld f ft (fb +: !%9) in let fpix = (fwh &: !%0xFFFF) *: (fwh >>: !%16) in
  if_ f (fpix >: !%0) (fun () -> let p0 = loff +: (fid <<: !%3) in
    let plen = List.nth (while_ f [loff +: !%1; !%0; !%1] (fun l -> (List.hd l <: lend) &: (List.nth l 2 ==: !%1)) (fun l ->
      let q, pl = List.hd l, List.nth l 1 in let bl = ld8u f raw q in let ok = (bl >: !%0) &: ((q +: !%1 +: bl) <=: lend) in
      if_ f ok (fun () -> ignore (while_ f [lane] (fun kl -> List.hd kl <: bl) (fun kl -> let k = List.hd kl in st8 f pay (p0 +: pl +: k) (ld8u f raw (q +: !%1 +: k)); [k +: !%32])));
      [sel f ok (q +: !%1 +: bl) q; sel f ok (pl +: bl) pl; sel f ok !%1 !%0])) 1 in
    if_ f (lane <: !%4) (fun () -> st8 f pay (p0 +: plen +: lane) !%0); wg_barrier f 1;
    let mcs_r = ld8u f raw loff in let mcs = sel f (mcs_r <: !%2) !%2 (sel f (mcs_r >: !%8) !%8 mcs_r) in let clr = !%1 <<: mcs and mw = mcs +: !%1 in let eoi = clr +: !%1 and cmask = (!%1 <<: mw) -: !%1 and nbits = plen <<: !%3 in
    let skip_c b0 = List.hd (while_ f [b0] (fun l -> let b = List.hd l in ifelse f ((b +: mw) <=: nbits) (fun () -> ((ld24u f pay (p0 +: (b >>: !%3)) >>: (b &: !%7)) &: cmask) ==: clr) (fun () -> i1 f false)) (fun l -> [List.hd l +: mw])) in
    let step12 = List.nth (while_ f [mcs +: !%2; ((!%1 <<: mcs) -: !%1) *: mw] (fun l -> List.hd l <: !%12) (fun l -> let w, a = List.hd l, List.nth l 1 in [w +: !%1; a +: (w <<: (w -: !%1))])) 1 in
    let cur0 = skip_c !%0 in let single = (plen <=: !%4096) |: ((cur0 +: step12 +: !%12) >: nbits) in
    let push1 l0 l1 = if_ f (lane ==: !%0) (fun () -> let eb = !%4 +: (atomic_add f eq !%0 !%1 *: !%6) in List.iteri (fun k v -> st f eq (eb +: !%k) v) [fid; p0; l0; l1; pbase; fpix]) in
    if_ f single (fun () -> push1 cur0 nbits);
    if_ f (single ==: i1 f false) (fun () ->
      let ne = List.nth (while_ f [cur0; !%0; !%0] (fun l -> (List.hd l <: nbits) &: (List.nth l 2 ==: !%0)) (fun l ->
        let cur, ei = List.hd l, List.nth l 1 in let t_only = ((cur +: step12 +: !%12) >: nbits) |: (ei >=: !%255) in
        if_ f t_only (fun () -> if_ f (lane ==: !%0) (fun () -> st f sm (ei <<: !%1) cur; st f sm ((ei <<: !%1) +: !%1) nbits));
        ifelse_l f t_only (fun () -> [nbits; ei +: !%1; !%1]) (fun () ->
          let best_p = List.nth (while_ f [cur +: step12; !%0x7FFFFFFF] (fun pl -> ((List.hd pl +: !%12) <=: nbits) &: (List.nth pl 1 ==: !%0x7FFFFFFF)) (fun pl ->
            let bp = List.hd pl in let pr = bp +: (lane *: !%12) in let inb = (pr +: !%12) <=: nbits in let c12 = ifelse f inb (fun () -> (ld24u f pay (p0 +: (pr >>: !%3)) >>: (pr &: !%7)) &: !%0xFFF) (fun () -> !%0) in
            [bp +: !%384; simd_min f (sel f (inb &: ((c12 ==: clr) |: (c12 ==: eoi))) pr !%0x7FFFFFFF)])) 1 in
          let fnd = best_p <: !%0x7FFFFFFF in let bc = ifelse f fnd (fun () -> (ld24u f pay (p0 +: (best_p >>: !%3)) >>: (best_p &: !%7)) &: !%0xFFF) (fun () -> !%0) in
          let is_c = fnd &: (bc ==: clr) in let end_b = sel f is_c best_p (sel f fnd (best_p +: !%12) nbits) in
          if_ f (lane ==: !%0) (fun () -> st f sm (ei <<: !%1) cur; st f sm ((ei <<: !%1) +: !%1) end_b);
          [ifelse f is_c (fun () -> skip_c (best_p +: !%12)) (fun () -> nbits); ei +: !%1; sel f is_c !%0 !%1]))) 1 in
      wg_barrier f 2; if_ f (ne ==: !%1) (fun () -> push1 (ld f sm !%0) (ld f sm !%1));
      if_ f (ne >: !%1) (fun () -> let eb0 = simd_or f (ifelse f (lane ==: !%0) (fun () -> atomic_add f eq !%0 ne) (fun () -> !%0)) in let pk4 = eb0 |: (ne <<: !%20) in
        ignore (while_ f [lane] (fun kl -> List.hd kl <: ne) (fun kl -> let k = List.hd kl in let eb = !%4 +: ((eb0 +: k) *: !%6) in
          List.iteri (fun m v -> st f eq (eb +: !%m) v) [fid |: !%0x80000000; p0; ld f sm (k <<: !%1); ld f sm ((k <<: !%1) +: !%1); pk4; !%0]; [k +: !%32]))))))
let build_lzw_decode () =
  with_ops "lzw_decode" [ty_gi8; ty_gi8; ty_gi32; ty_gi32; ty_gi32; ty_gi8; ty_gi32] 5 32 (fun f (!%) _ _ (+:) (-:) ( *: ) _ _ (<<:) (>>:) _ (&:) (|:) _ (==:) (<>:) (>:) (>=:) (<:) (<=:) _ _ _ _ ->
    let raw, pay, ft, eq, pbuf, pix, scr = arg f 0, arg f 1, arg f 2, arg f 3, arg f 4, arg f 5, arg f 6 in
    let wg = tgid f and lane = tid f in let neq = ld f eq !%0 and mode = ld f pbuf !%0 and mb = wg <<: !%13 in let pb_s = mb +: !%4096 and q_idx = !%1 +: mode in
    ignore (while_ f [!%1] (fun sl -> List.hd sl ==: !%1) (fun _ ->
      let eid = simd_or f (ifelse f (lane ==: !%0) (fun () -> atomic_add f eq q_idx !%1) (fun () -> !%0)) in let has = eid <: neq in
      if_ f has (fun () ->
        let eb = !%4 +: (eid *: !%6) in let fpk, p0, bit_lo, bit_hi, m4, m5 = ld f eq eb, ld f eq (eb +: !%1), ld f eq (eb +: !%2), ld f eq (eb +: !%3), ld f eq (eb +: !%4), ld f eq (eb +: !%5) in
        let fid = fpk &: !%0x7FFFFFFF and is_mul = (fpk >>: !%31) <>: !%0 in let fb = !%16 +: (fid *: !%12) in
        let fwh, m6, loff, pbase_f = ld f ft (fb +: !%4), ld f ft (fb +: !%6), ld f ft (fb +: !%7), ld f ft (fb +: !%9) in
        let fpix_f = (fwh &: !%0xFFFF) *: (fwh >>: !%16) and mcs_r = ld8u f raw loff in let mcs = sel f (mcs_r <: !%2) !%2 (sel f (mcs_r >: !%8) !%8 mcs_r) in let clr = !%1 <<: mcs in let eoi = clr +: !%1 in
        if_ f ((mode ==: !%0) &: is_mul &: (lane ==: !%0)) (fun () ->
          let finp = List.nth (while_ f [bit_lo; mcs +: !%1; clr +: !%2; !%0xFFFF; !%0; !%0; !%0] (fun l -> ((List.hd l +: List.nth l 1) <=: bit_hi) &: (List.nth l 5 <: fpix_f) &: (List.nth l 6 ==: !%0)) (fun l -> match l with [bit; cs; av; oldc; oldl; outp; _] ->
            let code = (ld24u f pay (p0 +: (bit >>: !%3)) >>: (bit &: !%7)) &: ((!%1 <<: cs) -: !%1) in let stop = code ==: eoi and is_clr = code ==: clr in let is_sym = (stop ==: i1 f false) &: (is_clr ==: i1 f false) in
            let is_lit = is_sym &: (code <: clr) and is_cmp = is_sym &: (code >: eoi) &: (code <: av) and kwk = is_sym &: (code ==: av) &: (oldc <>: !%0xFFFF) in
            let valid = is_lit |: is_cmp |: kwk in let plen = ifelse f is_cmp (fun () -> ld f scr (mb +: code)) (fun () -> sel f is_lit !%1 (sel f kwk (oldl +: !%1) !%0)) in
            let add_e = valid &: (oldc <>: !%0xFFFF) &: (av <: !%4096) in if_ f add_e (fun () -> st f scr (mb +: av) (oldl +: !%1)); let av2 = sel f add_e (av +: !%1) av in
            let cs2 = sel f is_clr (mcs +: !%1) (sel f (valid &: (av2 >=: (!%1 <<: cs)) &: (cs <: !%12)) (cs +: !%1) cs) in
            [bit +: cs; cs2; sel f is_clr (clr +: !%2) av2; sel f is_clr !%0xFFFF (sel f valid code oldc); sel f is_clr !%0 (sel f valid plen oldl); sel f valid (outp +: plen) outp; sel f (stop |: (is_sym &: (valid ==: i1 f false))) !%1 !%0] | _ -> failwith "c")) 5 in
          st f eq (eb +: !%5) finp);
        if_ f (mode ==: !%1) (fun () ->
          let b_info = ifelse_l f is_mul (fun () -> let eb0 = m4 &: !%0xFFFFF and ne = m4 >>: !%20 in let k = eid -: eb0 in
            let os = List.nth (while_ f [!%0; !%0] (fun l -> List.hd l <: k) (fun l -> let b, a = List.hd l, List.nth l 1 in let j = b +: lane in [b +: !%32; a +: simd_sum f (ifelse f (j <: k) (fun () -> ld f eq (!%9 +: ((eb0 +: j) *: !%6))) (fun () -> !%0))])) 1 in
            let rem_f = sel f (os <: fpix_f) (fpix_f -: os) !%0 and isl = (k +: !%1) ==: ne in [pbase_f +: os; sel f isl rem_f (sel f (m5 <: rem_f) m5 rem_f); rem_f; sel f isl !%1 !%0]) (fun () -> [m4; m5; m5; !%1]) in
          let pbase, fpix, rem_tail, isl_i = List.nth b_info 0, List.nth b_info 1, List.nth b_info 2, List.nth b_info 3 and tr_fill = sel f (((m6 >>: !%24) &: !%1) <>: !%0) ((m6 >>: !%16) &: !%0xFF) !%0 in
          let finp = List.nth (while_ f [bit_lo; mcs +: !%1; clr +: !%2; !%0xFFFF; !%0; !%0; !%0; !%0; !%0] (fun l -> ((List.hd l +: List.nth l 1) <=: bit_hi) &: (List.nth l 4 <: fpix) &: (List.nth l 8 ==: !%0)) (fun l -> match l with [bit; cs; av; oldc; outp; oldf; oldp; oldl; _] ->
            let s0 = ifelse_l f (lane ==: !%0) (fun () ->
              let code = (ld24u f pay (p0 +: (bit >>: !%3)) >>: (bit &: !%7)) &: ((!%1 <<: cs) -: !%1) in let stop = code ==: eoi and is_clr = code ==: clr in let is_sym = (stop ==: i1 f false) &: (is_clr ==: i1 f false) in
              let kwk = is_sym &: (code ==: av) &: (oldc <>: !%0xFFFF) and is_lit = is_sym &: (code <: clr) and is_cmp = is_sym &: (code >: eoi) &: (code <: av) in let valid = is_lit |: is_cmp |: kwk in
              let tup = ifelse_l f is_cmp (fun () -> let m = ld f scr (mb +: code) in let ml = m >>: !%16 in [ml; (m >>: !%8) &: !%255; m &: !%255; ifelse f (ml >: !%2) (fun () -> ld f scr (pb_s +: code)) (fun () -> !%0)]) (fun () -> [sel f is_lit !%1 (sel f kwk (oldl +: !%1) !%0); sel f is_lit code oldf; sel f is_lit code oldf; oldp]) in
              let plen, fbo, ebo, psrc = List.nth tup 0, List.nth tup 1, List.nth tup 2, List.nth tup 3 in if_ f (kwk &: (av <: !%4096)) (fun () -> st f scr (mb +: av) ((plen <<: !%16) |: (oldf <<: !%8) |: oldf); st f scr (pb_s +: av) oldp);
              let av1 = sel f (kwk &: (av <: !%4096)) (av +: !%1) av in let addn = valid &: (kwk ==: i1 f false) &: (oldc <>: !%0xFFFF) &: (av1 <: !%4096) in if_ f addn (fun () -> st f scr (mb +: av1) (((oldl +: !%1) <<: !%16) |: (oldf <<: !%8) |: fbo); st f scr (pb_s +: av1) oldp);
              let av2 = sel f addn (av1 +: !%1) av1 in let cs2 = sel f is_clr (mcs +: !%1) (sel f (valid &: (av2 >=: (!%1 <<: cs)) &: (cs <: !%12)) (cs +: !%1) cs) and ctl = sel f (stop |: (is_sym &: (valid ==: i1 f false))) !%1 !%0 |: sel f valid !%4 !%0 in
              [bit +: cs; cs2; sel f is_clr (clr +: !%2) av2; sel f is_clr !%0xFFFF (sel f valid code oldc); sel f valid fbo oldf; sel f valid outp oldp; sel f valid plen oldl; plen; psrc; fbo; ebo; ctl]) (fun () -> [!%0;!%0;!%0;!%0;!%0;!%0;!%0;!%0;!%0;!%0;!%0;!%0]) in
            let b_pl, b_ps, b_fb, b_eb, b_ct = simd_or f (List.nth s0 7), simd_or f (List.nth s0 8), simd_or f (List.nth s0 9), simd_or f (List.nth s0 10), simd_or f (List.nth s0 11) in
            if_ f ((b_ct &: !%4) <>: !%0) (fun () -> if_ f (lane ==: !%0) (fun () -> st8 f pix (pbase +: outp) b_fb); let pl1 = b_pl -: !%1 in
              if_ f (pl1 >: !%1) (fun () -> let lim = sel f ((outp +: pl1) <: fpix) pl1 (fpix -: outp) in ignore (while_ f [!%1 +: lane] (fun cl -> List.hd cl <: lim) (fun cl -> let k = List.hd cl in st8 f pix (pbase +: outp +: k) (ld8u f pix (pbase +: b_ps +: k)); [k +: !%32])));
              if_ f ((pl1 >: !%0) &: (lane ==: !%1) &: ((outp +: pl1) <: fpix)) (fun () -> st8 f pix (pbase +: outp +: pl1) b_eb));
            [List.nth s0 0; List.nth s0 1; List.nth s0 2; List.nth s0 3; outp +: b_pl; List.nth s0 4; List.nth s0 5; List.nth s0 6; b_ct &: !%1] | _ -> failwith "d")) 4 in
          if_ f (isl_i ==: !%1) (fun () -> ignore (while_ f [finp +: lane] (fun tl -> List.hd tl <: rem_tail) (fun tl -> let p = List.hd tl in st8 f pix (pbase +: p) tr_fill; [p +: !%32])))));
      [sel f has !%1 !%0])))
let build_canvas_roll () =
  with_ops "canvas_roll" [ty_gi8; ty_gi32; ty_gi8; ty_gi32; ty_gi32; ty_gi16; ty_gi32; ty_gi32] 4 32 (fun f (!%) _ _ (+:) (-:) ( *: ) _ _ (<<:) (>>:) (>>~) (&:) (|:) (^:) (==:) (<>:) (>:) (>=:) (<:) _ _ _ _ _ ->
    let raw, ft, pix, counts, work, dpool, dirty_ids, tout = arg f 0, arg f 1, arg f 2, arg f 3, arg f 4, arg f 5, arg f 6, arg f 7 in let sm = tg_sm f 1024 ty_p3i32 and tidg = tgid f and lane = tid f in
    let tb = ld f ft !%1 +: (tidg <<: !%3) in let s, ti, tx, ty, cw, ch, fbase, nframes = ld f ft tb, ld f ft (tb +: !%1), ld f ft (tb +: !%2), ld f ft (tb +: !%3), ld f ft (tb +: !%4), ld f ft (tb +: !%5), ld f ft (tb +: !%6), ld f ft (tb +: !%7) in
    let s8 = s <<: !%3 in let ntiles, slb = ld f counts (s8 +: !%1), ld f counts (s8 +: !%7) and wb = tidg <<: !%11 and tx0 = tx <<: !%5 and ty0 = ty <<: !%5 in
    let gx = tx0 +: lane and ycocg px = let b, g, r, a = px &: !%255, (px >>: !%8) &: !%255, (px >>: !%16) &: !%255, px >>: !%24 in let co = r -: b in let t = b +: (co >>~ !%1) in let cg = g -: t in [| t +: (cg >>~ !%1); co; cg; a |] in
    ignore (while_ f [!%0; !%1] (fun l -> List.hd l <: nframes) (fun l ->
      let fi, ceq = List.nth l 0, List.nth l 1 in let fb = !%16 +: ((fbase +: fi) *: !%12) in let fxy, fwh, poff, m6, pbase = ld f ft (fb +: !%3), ld f ft (fb +: !%4), ld f ft (fb +: !%5), ld f ft (fb +: !%6), ld f ft (fb +: !%9) in
      let fx, fy, fw, fh = fxy &: !%0xFFFF, fxy >>: !%16, fwh &: !%0xFFFF, fwh >>: !%16 and pcnt = m6 &: !%0xFFFF and tr_idx = (m6 >>: !%16) &: !%0xFF and has_tr = ((m6 >>: !%24) &: !%1) <>: !%0 and dmode = (m6 >>: !%25) &: !%7 and interl = ((m6 >>: !%28) &: !%1) <>: !%0 in
      let ovlp = (fw >: !%0) &: (fh >: !%0) &: (tx0 <: (fx +: fw)) &: ((tx0 +: !%32) >: fx) &: (ty0 <: (fy +: fh)) &: ((ty0 +: !%32) >: fy) in
      let gsl = slb +: (fi *: ntiles) +: ti in let slot = !%4 +: (gsl <<: !%2) and skip_f = (fi >: !%0) &: (ceq ==: !%1) &: (ovlp ==: i1 f false) in
      if_ f skip_f (fun () -> if_ f (lane ==: !%0) (fun () -> st f tout (slot +: !%1) !%0));
      if_ f (skip_f ==: i1 f false) (fun () ->
        if_ f ovlp (fun () -> ignore (while_ f [lane] (fun pl -> List.hd pl <: !%256) (fun pl -> let c = List.hd pl in let o = poff +: (c *: !%3) in
          st f sm c (ifelse f ((c <: pcnt) &: ((has_tr ==: i1 f false) |: (c <>: tr_idx))) (fun () -> ld8u f raw (o +: !%2) |: (ld8u f raw (o +: !%1) <<: !%8) |: (ld8u f raw o <<: !%16) |: !%0xFF000000) (fun () -> !%0)); [c +: !%32])));
        wg_barrier f 2;
        let p0 = (fh +: !%7) >>: !%3 in let p1 = p0 +: ((fh +: !%3) >>: !%3) in let p2 = p1 +: ((fh +: !%1) >>: !%2) in
        let unmap ry = sel f ((ry &: !%7) ==: !%0) (ry >>: !%3) (sel f ((ry &: !%7) ==: !%4) (p0 +: (ry >>: !%3)) (sel f ((ry &: !%3) ==: !%2) (p1 +: (ry >>: !%2)) (p2 +: (ry >>: !%1)))) in
        let inx = (gx <: cw) &: (gx >=: fx) &: (gx <: (fx +: fw)) in
        let rdrt = List.nth (while_ f [!%0; !%0] (fun yl -> List.hd yl <: !%32) (fun yl ->
          let y, drt = List.nth yl 0, List.nth yl 1 in let gy = ty0 +: y and idx = (y <<: !%5) +: lane in let inr = inx &: (gy <: ch) &: (gy >=: fy) &: (gy <: (fy +: fh)) in
          let prvc = ifelse f (fi ==: !%0) (fun () -> !%0) (fun () -> ld f work (wb +: idx)) and pdsp = ifelse f (fi ==: !%0) (fun () -> !%0) (fun () -> ld f work (wb +: !%1024 +: idx)) in
          let fg = ifelse f inr (fun () -> let ry = gy -: fy in ld f sm (ld8u f pix (pbase +: (sel f interl (unmap ry) ry *: fw) +: (gx -: fx)))) (fun () -> !%0) in
          let disp = sel f (inr &: ((fg >>: !%24) <>: !%0)) fg prvc in [y +: !%1; drt |: (disp ^: pdsp)])) 1 in
        let dirty = simd_or f rdrt <>: !%0 in
        if_ f (dirty ==: i1 f false) (fun () ->
          if_ f ((fi ==: !%0) |: ((dmode ==: !%2) &: ovlp)) (fun () -> ignore (while_ f [!%0] (fun yl -> List.hd yl <: !%32) (fun yl -> let y = List.hd yl in let gy = ty0 +: y and idx = (y <<: !%5) +: lane in let inr = inx &: (gy <: ch) &: (gy >=: fy) &: (gy <: (fy +: fh)) in
            if_ f (fi ==: !%0) (fun () -> st f work (wb +: idx) !%0; st f work (wb +: !%1024 +: idx) !%0); if_ f ((fi >: !%0) &: (dmode ==: !%2) &: inr) (fun () -> st f work (wb +: idx) !%0); [y +: !%1])));
          if_ f (lane ==: !%0) (fun () -> st f tout (slot +: !%1) !%0));
        if_ f dirty (fun () ->
          let didx = simd_or f (ifelse f (lane ==: !%0) (fun () -> atomic_add f tout !%1 !%1) (fun () -> !%0)) in let db = didx <<: !%12 in
          ignore (while_ f [!%0] (fun yl -> List.hd yl <: !%32) (fun yl -> let y = List.hd yl in let gy = ty0 +: y and idx = (y <<: !%5) +: lane in let inr = inx &: (gy <: ch) &: (gy >=: fy) &: (gy <: (fy +: fh)) in
            let prvc = ifelse f (fi ==: !%0) (fun () -> !%0) (fun () -> ld f work (wb +: idx)) and pdsp = ifelse f (fi ==: !%0) (fun () -> !%0) (fun () -> ld f work (wb +: !%1024 +: idx)) in
            let fg = ifelse f inr (fun () -> let ry = gy -: fy in ld f sm (ld8u f pix (pbase +: (sel f interl (unmap ry) ry *: fw) +: (gx -: fx)))) (fun () -> !%0) in
            let disp = sel f (inr &: ((fg >>: !%24) <>: !%0)) fg prvc in let ncanv = sel f (dmode ==: !%2) (sel f inr !%0 disp) (sel f (dmode ==: !%3) prvc disp) in
            if_ f ((fi ==: !%0) |: (ncanv <>: prvc)) (fun () -> st f work (wb +: idx) ncanv); if_ f ((fi ==: !%0) |: (disp <>: pdsp)) (fun () -> st f work (wb +: !%1024 +: idx) disp);
            let vc, vp = ycocg disp, ycocg pdsp in for c = 0 to 3 do st f dpool (db +: !%(c * 1024) +: idx) (cast f 0 ty_i16 (vc.(c) -: vp.(c))) done; [y +: !%1]));
          if_ f (lane ==: !%0) (fun () -> st f dirty_ids didx gsl; st f tout slot didx; st f tout (slot +: !%1) (fi |: (tx <<: !%16) |: (ty <<: !%24)))));
        wg_barrier f 2);
      [fi +: !%1; sel f skip_f !%1 (sel f (dmode <: !%2) !%1 !%0)])))
let build_haar_cca3 () =
  with_ops "haar_cca3" [ty_gi16; ty_gi32; ty_gi8; ty_gi32] 2 32 (fun f (!%) (!%%) u64 (+:) (-:) ( *: ) _ _ (<<:) (>>:) (>>~) (&:) (|:) (^:) (==:) (<>:) (>:) (>=:) (<:) _ _ _ _ _ ->
    let dpool, dirty_ids, tpool, tout = arg f 0, arg f 1, arg f 2, arg f 3 in let sm = tg_sm f 5120 ty_p3i32 and didx = tgid f and lane = tid f in
    let gsl = ld f dirty_ids didx in let slot = !%4 +: (gsl <<: !%2) and db = didx <<: !%12 in let meta = ld f tout (slot +: !%1) and zz_nz v = ((v <<: !%1) ^: (v >>~ !%31)) -: !%1 in
    let fi, tx, ty = meta &: !%0xFFFF, (meta >>: !%16) &: !%255, meta >>: !%24 and hstep p00 p01 p10 p11 =
      let hx0 = p00 -: p01 in let lx0 = p01 +: (hx0 >>~ !%1) in let hx1 = p10 -: p11 in let lx1 = p11 +: (hx1 >>~ !%1) in let hl = lx0 -: lx1 and hh = hx0 -: hx1 in (lx1 +: (hl >>~ !%1), hl, hx1 +: (hh >>~ !%1), hh) in
    for c = 0 to 3 do let cb = db +: !%(c * 1024) in
      ignore (while_ f [!%0] (fun yl -> List.hd yl <: !%32) (fun yl -> let y = List.hd yl in let idx = (y <<: !%5) +: lane in st f sm idx (cast f 2 ty_i32 (ld f dpool (cb +: idx))); [y +: !%1])); wg_barrier f 2;
      let fsrc = List.nth (while_ f [!%16; !%0; !%1024] (fun ll -> List.hd ll >=: !%1) (fun ll -> match ll with [lv; src; dst] ->
        if_ f (lane <: lv) (fun () -> let str = lv <<: !%1 and l2 = lv *: lv in ignore (while_ f [!%0] (fun yl -> List.hd yl <: lv) (fun yl ->
          let y = List.hd yl in let r0 = src +: ((y <<: !%1) *: str) +: (lane <<: !%1) in let r1 = r0 +: str in
          let llv, hl, lh, hh = hstep (ld f sm r0) (ld f sm (r0 +: !%1)) (ld f sm r1) (ld f sm (r1 +: !%1)) in let o = cb +: l2 +: (y *: lv) +: lane in
          st f dpool o (cast f 0 ty_i16 hl); st f dpool (o +: l2) (cast f 0 ty_i16 lh); st f dpool (o +: (l2 <<: !%1)) (cast f 0 ty_i16 hh); st f sm (dst +: (y *: lv) +: lane) llv; [y +: !%1])));
        wg_barrier f 2; [lv >>: !%1; dst; src] | _ -> failwith "lv")) 1 in
      if_ f (lane ==: !%0) (fun () -> st f dpool cb (cast f 0 ty_i16 (ld f sm fsrc))); if c < 3 then wg_barrier f 2
    done; wg_barrier f 1;
    let leaf_scan widx mz0 = let base = db +: (widx <<: !%6) in while_ f [!%0; !%%0L; mz0] (fun bl -> List.hd bl <: !%64) (fun bl -> match bl with [st_i; msk; mz] ->
      let b = (st_i +: lane) &: !%63 in let v = cast f 2 ty_i32 (ld f dpool (base +: b)) in let nz = v <>: !%0 and zz = zz_nz v in [st_i +: !%1; msk |: sel f nz (!%%1L <<: u64 b) !%%0L; sel f (nz &: (zz >: mz)) zz mz] | _ -> failwith "b") in
    let r0 = leaf_scan lane !%0 in let lm0 = List.nth r0 1 in let r1 = leaf_scan (lane +: !%32) (List.nth r0 2) in let lm1 = List.nth r1 1 in
    let has0, has1 = lm0 <>: !%%0L, lm1 <>: !%%0L and max_zz = simd_max f (List.nth r1 2) and bbit = !%1 <<: lane in
    let c0, c1 = sel f has0 !%1 !%0, sel f has1 !%1 !%0 in let root_m = u64 (simd_or f (sel f has0 bbit !%0)) |: (u64 (simd_or f (sel f has1 bbit !%0)) <<: !%%32L) in
    let k0 = simd_sum f c0 in let k = k0 +: simd_sum f c1 and rk0 = simd_excl f c0 and rk1 = k0 +: simd_excl f c1 in
    let occ = simd_sum f (pop64 f lm0 +: pop64 f lm1) and s16 = sel f (max_zz >: !%255) !%1 !%0 in let hlen = !%2 +: s16 and slen = (!%1 +: k) <<: !%3 in let elen = sel f (occ >: !%0) (hlen +: !%4 +: slen +: (occ <<: s16)) !%0 in
    if_ f (lane ==: !%0) (fun () -> st f tout (slot +: !%1) (elen |: (k <<: !%16) |: (s16 <<: !%24)));
    if_ f (occ >: !%0) (fun () ->
      let poff = simd_or f (ifelse f (lane ==: !%0) (fun () -> atomic_add f tout !%0 elen) (fun () -> !%0)) in
      let mp = poff +: hlen in let sp = mp +: !%4 and st64 p64 v64 = for b = 0 to 7 do st8 f tpool (p64 +: !%b) (cast f 0 ty_i32 (v64 >>: !%%(Int64.of_int (b*8)))) done in
      if_ f (lane ==: !%0) (fun () -> st f tout slot poff;
        if_ f (s16 ==: !%1) (fun () -> st8 f tpool poff !%0x3E; st8 f tpool (poff +: !%1) !%0x0D; st8 f tpool (poff +: !%2) !%4);
        if_ f (s16 ==: !%0) (fun () -> st8 f tpool poff !%0x3C; st8 f tpool (poff +: !%1) !%4);
        List.iteri (fun i v -> st8 f tpool (mp +: !%i) v) [fi; fi >>: !%8; tx; ty]; st64 sp root_m);
      if_ f has0 (fun () -> st64 (sp +: !%8 +: (rk0 <<: !%3)) lm0); if_ f has1 (fun () -> st64 (sp +: !%8 +: (rk1 <<: !%3)) lm1);
      ignore (while_ f [!%0; sp +: slen] (fun vl -> List.hd vl <: !%4096) (fun vl ->
        let base, cur = List.nth vl 0, List.nth vl 1 in let v = cast f 2 ty_i32 (ld f dpool (db +: base +: lane)) in let nz = v <>: !%0 in let cv = sel f nz !%1 !%0 in
        let rk = simd_excl f cv and wt = simd_sum f cv in if_ f nz (fun () -> let zz = zz_nz v and dst = cur +: (rk <<: s16) in st8 f tpool dst zz; if_ f (s16 ==: !%1) (fun () -> st8 f tpool (dst +: !%1) (zz >>: !%8)));
        [base +: !%32; cur +: (wt <<: s16)]))))
let build_stream_layout () = with_ops "stream_layout" [ty_gi32; ty_gi32; ty_gi32; ty_gi32; ty_gi32; ty_gi32; ty_gi64; ty_gi8; ty_gi16; ty_gi32; ty_gi32] 3 32
  (fun f (!%) (!%%) u64 (+:) (-:) ( *: ) _ _ (<<:) (>>:) _ (&:) _ (^:) (==:) _ (>:) _ (<:) _ smix sc_bef sc_chd sc_spc ->
    let counts, ft, pbuf, tout, smeta, smap, kr2b, wire, wscope, spans, ind = arg f 0, arg f 1, arg f 2, arg f 3, arg f 4, arg f 5, arg f 6, arg f 7, arg f 8, arg f 9, arg f 10 in
    let lane = tid f and ns = ld f smeta !%2 and is_p0 = ld f pbuf !%0 ==: !%0 and kr0 = sc_chd !%%0L !%7 !%2 in let kr1 = sc_spc kr0 !%12 in
    let mk_m12 s = let s8 = s <<: !%3 in let nf, fbase = ld f counts s8, ld f counts (s8 +: !%4) in let cwh = ifelse f (nf >: !%0) (fun () -> ld f ft (!%18 +: (fbase *: !%12))) (fun () -> !%0) in
      let cw, ch = cwh &: !%0xFFFF, cwh >>: !%16 in [| !%0x48; !%0x43; !%0x30; !%0x31; cw &: !%255; cw >>: !%8; ch &: !%255; ch >>: !%8; nf &: !%255; nf >>: !%8; !%0; !%0 |] in
    if_ f is_p0 (fun () -> let s = tgid f in if_ f (s <: ns) (fun () ->
      let s8 = s <<: !%3 in let nsl, slb = ld f counts (s8 +: !%3), ld f counts (s8 +: !%7) in
      let sr = while_ f [!%0; !%0; !%0] (fun sl -> List.hd sl <: nsl) (fun sl -> match sl with [base; wa; spa] ->
        let idx = base +: lane in let ok = idx <: nsl in let gsl = slb +: idx in let tsl = !%4 +: (gsl <<: !%2) in let el = ifelse f ok (fun () -> ld f tout (tsl +: !%1) &: !%0xFFFF) (fun () -> !%0) in
        let c4 = sel f (el >: !%0) !%4 !%0 in if_ f ok (fun () -> st f tout (tsl +: !%2) (!%21 +: wa +: simd_excl f el); st f tout (tsl +: !%3) (!%3 +: spa +: simd_excl f c4); st f smap gsl s);
        [base +: !%32; wa +: simd_sum f el; spa +: simd_sum f c4] | _ -> failwith "s") in
      if_ f (lane ==: !%0) (fun () -> let m12 = mk_m12 s and mh = ref !%%0x4d4554415f534350L in for i = 0 to 11 do mh := smix (!mh ^: u64 m12.(i)) done;
        let mb = !%4 +: (s <<: !%2) in st f smeta (mb +: !%1) (!%23 +: List.nth sr 1); st f smeta (mb +: !%3) (!%5 +: List.nth sr 2); st f kr2b s (smix (kr1 ^: !mh)))));
    if_ f (is_p0 ==: i1 f false) (fun () ->
      let put_sp idx wo wl rl s = let b = idx <<: !%2 in List.iteri (fun k v -> st f spans (b +: !%k) v) [wo; wl; rl; s] in
      let sc_mag, sc_b1, sc_re, sc_rm = sc_bef !%%0L !%1 !%0 !%1, sc_bef !%%0L !%2 !%0 !%1, sc_bef kr0 !%3 !%0 !%2, sc_bef kr1 !%6 !%12 !%2 in
      let res = while_ f [!%0; !%0; !%0] (fun l -> List.hd l <: ns) (fun l -> match l with [base; wa; spa] ->
        let s = base +: lane in let ok = s <: ns in let mb = !%4 +: (s <<: !%2) in let ws = ifelse f ok (fun () -> ld f smeta (mb +: !%1)) (fun () -> !%0) and sps = ifelse f ok (fun () -> ld f smeta (mb +: !%3)) (fun () -> !%0) in
        let w0 = wa +: simd_excl f ws and sp0 = spa +: simd_excl f sps in
        if_ f ok (fun () -> st f smeta mb w0; st f smeta (mb +: !%2) sp0; let m12 = mk_m12 s and kr2 = ld f kr2b s in let sc_b2 = sc_bef kr2 !%2 !%12 !%2 in
          Array.iteri (fun i v -> st8 f wire (w0 +: !%i) !%v) [|0x43;0x43;0x41;0x33;0x07;0x80;0x20;0x0C;0x0C|];
          for i = 0 to 11 do st8 f wire (w0 +: !%(9 + i)) m12.(i) done; for i = 0 to 3 do st f wscope (w0 +: !%i) sc_mag done;
          List.iteri (fun i v -> st f wscope (w0 +: !%(4 + i)) v) [sc_b1; sc_re; sc_re; sc_bef kr0 !%4 !%0 !%2; sc_bef kr1 !%5 !%12 !%2]; for i = 9 to 20 do st f wscope (w0 +: !%i) sc_rm done;
          put_sp sp0 w0 !%4 !%3 s; put_sp (sp0 +: !%1) (w0 +: !%4) !%5 !%3 s; put_sp (sp0 +: !%2) (w0 +: !%9) !%12 !%4 s;
          let we = w0 +: ws -: !%2 and spe = sp0 +: sps -: !%2 in st8 f wire we !%0; st8 f wire (we +: !%1) !%0; st f wscope we sc_b2; st f wscope (we +: !%1) sc_b1; put_sp spe we !%1 !%7 s; put_sp (spe +: !%1) (we +: !%1) !%1 !%7 s);
        [base +: !%32; wa +: simd_sum f ws; spa +: simd_sum f sps] | _ -> failwith "p") in
      if_ f (lane ==: !%0) (fun () -> let nsp = List.nth res 2 in st f smeta !%0 (List.nth res 1); st f smeta !%1 nsp; st f ind !%6 ((nsp +: !%31) >>: !%5); st f ind !%7 !%1; st f ind !%8 !%1)))
let build_pack_streams () = with_ops "pack_streams" [ty_gi32; ty_gi32; ty_gi8; ty_gi32; ty_gi32; ty_gi64; ty_gi8; ty_gi16; ty_gi32; ty_gi16] 6 32
  (fun f (!%) (!%%) u64 (+:) (-:) _ _ _ (<<:) (>>:) _ (&:) _ (^:) (==:) _ (>:) _ (<:) _ smix sc_bef sc_chd sc_spc ->
    let tout, dirty_ids, tpool, smeta, smap, kr2b, wire, wscope, spans, ane_in = arg f 0, arg f 1, arg f 2, arg f 3, arg f 4, arg f 5, arg f 6, arg f 7, arg f 8, arg f 9 in
    let gsl = ld f dirty_ids (tgid f) and lane = tid f in let sl = !%4 +: (gsl <<: !%2) in let pk = ld f tout (sl +: !%1) in let el = pk &: !%0xFFFF in
    if_ f (el >: !%0) (fun () -> let poff = ld f tout sl and s = ld f smap gsl in let mb = !%4 +: (s <<: !%2) in
      let cwp = ld f smeta mb +: ld f tout (sl +: !%2) and csp = ld f smeta (mb +: !%2) +: ld f tout (sl +: !%3) and kr2 = ld f kr2b s in
      let k = (pk >>: !%16) &: !%255 and s16 = pk >>: !%24 in let hlen = !%2 +: s16 and slen = (!%1 +: k) <<: !%3 in let send = hlen +: !%4 +: slen in
      let spb = sel f (s16 ==: !%1) !%13 !%12 and mrk = sel f (s16 ==: !%1) !%0x3E !%0x3C and sc_b2 = sc_bef kr2 !%2 !%12 !%2 in
      let kt0 = sc_chd kr2 mrk !%3 in let kts = sel f (s16 ==: !%1) (sc_spc kt0 !%13) kt0 and moff = poff +: hlen and th = ref !%%0x4d4554415f534350L in
      for b = 0 to 3 do th := smix (!th ^: u64 (ld8u f tpool (moff +: !%b))) done; let kt1 = smix (kts ^: !th) in let sctm, scts, sctv = sc_bef kts !%6 spb !%3, sc_bef kt1 !%7 spb !%3, sc_bef kt1 !%8 spb !%3 in
      ignore (while_ f [lane] (fun cl -> List.hd cl <: el) (fun cl -> let j = List.hd cl in let bv = ld8u f tpool (poff +: j) and dst = cwp +: j in st8 f wire dst bv;
        if_ f (dst <: !%32768) (fun () -> st f ane_in dst (cast f 0 ty_i16 bv));
        st f wscope dst (sel f (j ==: !%0) sc_b2 (sel f ((s16 ==: !%1) &: (j ==: !%1)) (sc_bef kt0 !%4 !%12 !%3) (sel f (j <: hlen) (sc_bef kts !%5 spb !%3) (sel f (j <: (hlen +: !%4)) sctm (sel f (j <: send) scts sctv))))); [j +: !%32]));
      if_ f (lane ==: !%0) (fun () -> let put_sp idx wo wl rl = let b = idx <<: !%2 in List.iteri (fun m v -> st f spans (b +: !%m) v) [wo; wl; rl; s] in
        put_sp csp cwp hlen !%3; put_sp (csp +: !%1) (cwp +: hlen) !%4 !%4; put_sp (csp +: !%2) (cwp +: hlen +: !%4) slen !%5; put_sp (csp +: !%3) (cwp +: send) (el -: send) !%6)))
let build_clodtok_viterbi () =
  with_ops "clodtok_viterbi" [ty_gi8; ty_gi32; ty_gi32; ty_gi8; ty_gi32; ty_gi32; ty_gi32; ty_gi32] 5 32 (fun f (!%) (!%%) u64 (+:) (-:) ( *: ) _ _ (<<:) (>>:) _ (&:) (|:) (^:) (==:) (<>:) (>:) (>=:) (<:) (<=:) _ _ _ _ ->
    let wire, smeta, vmeta, vpool, pbuf, spans, squeue, dp_pk = arg f 0, arg f 1, arg f 2, arg f 3, arg f 4, arg f 5, arg f 6, arg f 7 in
    let sm32 = tg_sm f 4096 ty_p3i32 and raw_id = gid f and lane = tid f and nsp = ld f smeta !%1 and mode = ld f pbuf !%0 and vsc = cast f 11 ty_gi64 vmeta in
    let pm_base = !%65798 +: (ld f vmeta !%1 <<: !%1) and aord = ld f vmeta !%65796 and maxl = ld f vmeta !%2 and zero_k = !%%0x00007FFFFFFFFFFFL and qcap = (ld f smeta !%0 >>: !%8) +: nsp +: !%64 in
    let solve w0 wlen =
      let k0 = List.nth (while_ f [wlen -: !%1; !%0; zero_k] (fun l -> cmp f 39 (List.hd l) !%0) (fun l -> match l with [i; nxt_b; nxt_k] ->
        let wi = w0 +: i in let fb = ld8u f wire wi and hn1 = (i +: !%1) <: wlen and ak = nxt_k +: !%%0x0001000000000000L in
        let hitb = hn1 &: (((ld f vmeta (!%4 +: fb) >>: (nxt_b &: !%31)) &: !%1) <>: !%0) in
        let bst = ifelse_l f hitb (fun () ->
          let pkp = ld f vmeta (!%260 +: ((fb <<: !%8) |: nxt_b)) in let p0 = pkp &: !%0xFFFF in let p1 = p0 +: ((pkp >>: !%16) &: !%0xFFF) and rem_t = wlen -: i -: !%2 in
          let w_t4 = ifelse f (rem_t >=: !%4) (fun () -> ld16u f wire (wi +: !%2) |: (ld16u f wire (wi +: !%4) <<: !%16))
            (fun () -> ifelse f (rem_t >=: !%1) (fun () -> ld8u f wire (wi +: !%2)) (fun () -> !%0) |: ifelse f (rem_t >=: !%2) (fun () -> ld8u f wire (wi +: !%3) <<: !%8) (fun () -> !%0) |: ifelse f (rem_t >=: !%3) (fun () -> ld8u f wire (wi +: !%4) <<: !%16) (fun () -> !%0)) in
          let r = while_ f [p0; ak; aord; fb; !%1] (fun bl -> List.hd bl <: p1) (fun bl -> match bl with [p; bk; bo; bid; bln] ->
            let pb = pm_base +: (p <<: !%2) in let id_ln, pord, tail4, poff = ld f vmeta pb, ld f vmeta (pb +: !%1), ld f vmeta (pb +: !%2), ld f vmeta (pb +: !%3) in
            let pid, pln = id_ln &: !%0xFFFF, id_ln >>: !%16 in let sh = sel f (pln >=: !%6) !%0 ((pln -: !%2) <<: !%3) in let h_ok = ((i +: pln) <=: wlen) &: (((w_t4 ^: tail4) &: sel f (pln >=: !%6) !%(-1) ((!%1 <<: sh) -: !%1)) ==: !%0) in
            let mok = ifelse f (h_ok &: (pln >: !%6)) (fun () -> List.nth (while_ f [!%6; !%1] (fun ml -> (List.hd ml <: pln) &: (List.nth ml 1 ==: !%1)) (fun ml -> let k = List.hd ml in [k +: !%1; sel f (ld8u f wire (wi +: k) ==: ld8u f vpool (poff +: k)) !%1 !%0])) 1 ==: !%1) (fun () -> h_ok) in
            let nxt = ifelse_l f mok (fun () ->
              let ip = i +: pln in let suf = ifelse f (ip <: wlen) (fun () -> let rs = ((ip &: !%15) <<: !%5) +: lane in u64 (ld f sm32 rs) |: (u64 (ld f sm32 (!%512 +: rs)) <<: !%%32L)) (fun () -> zero_k) in
              let ck = suf +: ld f vsc (!%32899 +: pid) in let bt = (ck <: bk) |: ((ck ==: bk) &: (pord <: bo)) in [sel f bt ck bk; sel f bt pord bo; sel f bt pid bid; sel f bt pln bln]) (fun () -> [bk; bo; bid; bln]) in
            (p +: !%1) :: nxt | _ -> failwith "b") in [List.nth r 1; List.nth r 3; List.nth r 4]) (fun () -> [ak; fb; !%1]) in
        let bk, bid, bln = List.nth bst 0, List.nth bst 1, List.nth bst 2 and rs0 = ((i &: !%15) <<: !%5) +: lane in
        st f sm32 rs0 (cast f 0 ty_i32 bk); st f sm32 (!%512 +: rs0) (cast f 0 ty_i32 (bk >>: !%%32L)); st f dp_pk wi ((bid <<: !%16) |: bln); [i -: !%1; fb; bk] | _ -> failwith "v")) 2 in
      cast f 0 ty_i32 (k0 >>: !%%48L) in
    let push_sl sw0 swl psp = let b = sel f (swl <=: !%240) !%0 (sel f (swl <=: !%320) !%1 (sel f (swl <=: !%768) !%2 !%3)) in
      let qb = !%8 +: (((b *: qcap) +: atomic_add f squeue b !%1) *: !%3) in st f squeue qb sw0; st f squeue (qb +: !%1) swl; st f squeue (qb +: !%2) psp in
    if_ f (mode ==: !%0) (fun () -> let b128 = raw_id &: !%(-128) and off = raw_id &: !%127 in let sp = sel f ((b128 +: !%128) <=: nsp) (b128 +: ((off &: !%31) <<: !%2) +: (off >>: !%5)) raw_id in
      if_ f (sp <: nsp) (fun () -> let sb = sp <<: !%2 in let w0, wl0 = ld f spans sb, ld f spans (sb +: !%1) in
        if_ f (wl0 <=: !%64) (fun () -> st f spans (sb +: !%2) (solve w0 wl0));
        if_ f ((wl0 >: !%64) &: ((wl0 <=: !%384) |: (maxl >: !%15))) (fun () -> push_sl w0 wl0 sp);
        if_ f ((wl0 >: !%384) &: (maxl <=: !%15)) (fun () -> st f spans (sb +: !%2) !%0; let wend = w0 +: wl0 and pflg = sp |: !%0x80000000 in
          ignore (while_ f [w0] (fun cl -> List.hd cl <: wend) (fun cl -> let cur = List.hd cl in let rem = wend -: cur in
            let cut = ifelse f (rem <=: !%384) (fun () -> wend) (fun () -> let h1 = cur +: !%352 and h2 = wend -: !%32 in let lim = sel f (h1 <: h2) h1 h2 in
              let fd = while_ f [cur +: !%256; !%0] (fun fl -> (List.hd fl <: lim) &: (List.nth fl 1 ==: !%0)) (fun fl -> let cnd = List.hd fl in
                let ok = List.nth (while_ f [!%1; !%1] (fun dl -> (List.hd dl <: maxl) &: (List.nth dl 1 ==: !%1)) (fun dl -> let d = List.hd dl in let p = cnd -: d in
                  [d +: !%1; sel f ((ld f vmeta (!%260 +: ((ld8u f wire p <<: !%8) |: ld8u f wire (p +: !%1))) >>: !%28) >: d) !%0 !%1])) 1 in
                [sel f (ok ==: !%1) cnd (cnd +: !%1); ok]) in sel f (List.nth fd 1 ==: !%1) (List.hd fd) wend) in
            push_sl cur (cut -: cur) pflg; [cut])))));
    if_ f (mode ==: !%1) (fun () -> ignore (while_ f [!%3] (fun bl -> cmp f 39 (List.hd bl) !%0) (fun bl -> let b = List.hd bl in let nq = ld f squeue b in
      ignore (while_ f [!%1] (fun sl -> List.hd sl ==: !%1) (fun _ ->
        let base = simd_or f (ifelse f (lane ==: !%0) (fun () -> atomic_add f squeue (!%4 +: b) !%32) (fun () -> !%0)) in let hb = base <: nq in
        if_ f (hb &: ((base +: lane) <: nq)) (fun () -> let qb = !%8 +: (((b *: qcap) +: base +: lane) *: !%3) in let cp = solve (ld f squeue qb) (ld f squeue (qb +: !%1)) and psp = ld f squeue (qb +: !%2) in
          let dst = ((psp &: !%0x7FFFFFFF) <<: !%2) +: !%2 in if_ f ((psp >>: !%31) <>: !%0) (fun () -> ignore (atomic_add f spans dst cp)); if_ f ((psp >>: !%31) ==: !%0) (fun () -> st f spans dst cp));
        [sel f hb !%1 !%0])); [b -: !%1]))))
let build_scan_spans () =
  with_ops "scan_spans" [ty_gi32; ty_gi32; ty_gi32; ty_gi32; ty_gi32] 1 32 (fun f (!%) _ _ (+:) _ _ _ _ (<<:) _ _ _ _ _ (==:) _ _ _ (<:) _ _ _ _ _ ->
    let pbuf, smeta, spans, ibounds, squeue = arg f 0, arg f 1, arg f 2, arg f 3, arg f 4 in let lane = tid f and ns = ld f smeta !%2 and is_p0 = ld f pbuf !%0 ==: !%0 in
    if_ f is_p0 (fun () -> let s = tgid f in if_ f (s <: ns) (fun () ->
      let mb = !%4 +: (s <<: !%2) in let spo, spc = ld f smeta (mb +: !%2), ld f smeta (mb +: !%3) in
      let st_tot = List.nth (while_ f [!%0; !%0] (fun l -> List.hd l <: spc) (fun l ->
        let base, acc = List.nth l 0, List.nth l 1 in let idx = base +: lane in let ok = idx <: spc in let sb = ((spo +: idx) <<: !%2) +: !%2 in
        let c = ifelse f ok (fun () -> ld f spans sb) (fun () -> !%0) in if_ f ok (fun () -> st f spans sb (acc +: simd_excl f c)); [base +: !%32; acc +: simd_sum f c])) 1 in
      if_ f (lane ==: !%0) (fun () -> st f ibounds ((s <<: !%1) +: !%1) st_tot)));
    if_ f (is_p0 ==: i1 f false) (fun () ->
      let tot = List.nth (while_ f [!%0; !%0] (fun l -> List.hd l <: ns) (fun l -> let base, acc = List.nth l 0, List.nth l 1 in let s = base +: lane in let ok = s <: ns in
        let c = ifelse f ok (fun () -> ld f ibounds ((s <<: !%1) +: !%1)) (fun () -> !%0) in if_ f ok (fun () -> st f ibounds (s <<: !%1) (acc +: simd_excl f c)); [base +: !%32; acc +: simd_sum f c])) 1 in
      if_ f (lane <: !%8) (fun () -> st f squeue lane !%0); if_ f (lane ==: !%0) (fun () -> st f smeta !%3 tot)))
let build_clodtok_emit () =
  with_ops "clodtok_emit" [ty_gi32; ty_gi32; ty_gi32; ty_gi32; ty_gi16; ty_gi16; ty_gi16] 5 32 (fun f (!%) _ _ (+:) _ _ _ _ (<<:) (>>:) _ (&:) _ _ _ _ (>:) _ (<:) (<=:) _ _ _ _ ->
    let smeta, spans, ibounds, dp_pk, wscope, oids, osc = arg f 0, arg f 1, arg f 2, arg f 3, arg f 4, arg f 5, arg f 6 in
    let raw_id = gid f and nsp = ld f smeta !%1 in let b128 = raw_id &: !%(-128) and off = raw_id &: !%127 in let sp = sel f ((b128 +: !%128) <=: nsp) (b128 +: ((off &: !%31) <<: !%2) +: (off >>: !%5)) raw_id in
    if_ f (sp <: nsp) (fun () -> let sb = sp <<: !%2 in let w0, wlen, ltoff, s = ld f spans sb, ld f spans (sb +: !%1), ld f spans (sb +: !%2), ld f spans (sb +: !%3) in
      ignore (while_ f [!%0; ld f ibounds (s <<: !%1) +: ltoff] (fun l -> List.hd l <: wlen) (fun l -> let i, op = List.nth l 0, List.nth l 1 in let wi = w0 +: i in let pk = ld f dp_pk wi in
        let stp = sel f ((pk &: !%0xFFFF) >: !%0) (pk &: !%0xFFFF) !%1 in st f oids op (cast f 0 ty_i16 (pk >>: !%16)); st f osc op (ld f wscope wi); [i +: stp; op +: !%1]))))
let k_md_fixed = [| "wchar_size";"frame-pointer";"air.max_device_buffers";"air.max_constant_buffers";"air.max_threadgroup_buffers";"air.max_textures";"air.max_read_write_textures";"air.max_samplers";"air.compile.fast_math_disable";"Metal";"air.buffer";"air.location_index";"air.read";"air.read_write";"air.address_space";"air.arg_type_size";"air.arg_type_align_size";"air.arg_type_name";"air.arg_name";"float";"uint";"air.thread_position_in_grid";"air.threadgroup_position_in_grid";"air.thread_index_in_threadgroup";"air.max_work_group_size";"int";"air.compile.fast_math_enable";"uchar";"ushort";"ulong";"half";"half2";"ushort2" |]
let serialize_bc (f : fn) =
  let bw = mk_bw () and insts = Array.of_list (List.rev f.insts) and intrs = Array.of_list f.intrs and consts = Array.of_list f.consts in
  let ng = if f.sm_bytes > 0 then 1 else 0 and ni = Array.length intrs and nc = Array.length consts and nbuf = Array.length f.buf_tys in
  let npar = nbuf + 3 and nf = ni + 1 in let kfn_ty = ty_base + ni in let kptr_ty = kfn_ty + 1 and kval_id = ng + ni in
  let c_base = ng + nf in let md_base = c_base + nc and md_cnt = 16 + npar in let a_base = md_base + md_cnt in let f_reg = a_base + npar in
  emit bw 0xDEC04342 32; enter_blk bw 13 5; srec bw 1 "LLVM14.0.6"; reci bw 2 [0]; exit_blk bw; enter_blk bw 8 3; reci bw 1 [2]; enter_blk bw 17 4; reci bw 1 [kptr_ty + 1];
  List.iter (fun (c, o) -> reci bw c o) [(2,[]);(7,[1]);(7,[8]);(7,[16]);(7,[32]);(7,[64]);(3,[]);(8,[2;1]);(8,[3;1]);(8,[4;1]);(8,[5;1]);(8,[2;3]);(8,[4;3]);(8,[5;3]);(11,[max 64 f.sm_bytes;2]);(8,[14;3])];
  Array.iter (fun (_, rty, atys) -> reci bw 21 (0 :: rty :: Array.to_list atys)) intrs;
  reci bw 21 (0 :: 0 :: (Array.to_list f.buf_tys @ [ty_i32; ty_i32; ty_i32])); reci bw 8 [kfn_ty; 0]; exit_blk bw;
  enter_blk bw 10 3; let sc s = List.init (String.length s) (fun i -> Char.code s.[i]) in
  reci bw 3 ([1;0xFFFFFFFF;0;43;0;18;4] @ sc "max-work-group-size" @ [0] @ sc (string_of_int f.threads) @ [0;4] @ sc "min-legal-vector-width" @ [0;48;0]);
  exit_blk bw; enter_blk bw 9 3; reci bw 2 [1]; exit_blk bw; srec bw 2 "air64_v28-apple-macosx26.0.0";
  srec bw 3 "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32";
  srec bw 5 "air.externally_defined"; let strtab = Buffer.create 256 in
  if f.sm_bytes > 0 then (Buffer.add_string strtab "sm"; reci bw 7 [0;2;ty_sm5120;(3 lsl 2) lor 2;c_base+f.sm_cidx+1;3;5;0;0;0;1;0;0;0;0;1]);
  for i = 0 to nf - 1 do let isk = (i = ni) in let nm = if isk then f.name else (let (n, _, _) = intrs.(i) in n) in
    let pos = Buffer.length strtab in Buffer.add_string strtab nm; let ops = Array.make 21 0 in
    ops.(0)<-pos; ops.(1)<-String.length nm; ops.(2)<-ty_base+i; ops.(4)<-(if isk then 0 else 1); ops.(6)<-(if isk then 1 else 0); ops.(11)<-2; reci bw 8 (Array.to_list ops) done;
  emit bw 2 bw.w; vbr_i bw 2 5; emit bw 1 1; vbr_i bw 13 8; emit bw 0 1; emit bw 1 3; vbr_i bw 32 5; emit bw 4 bw.w; let vst_bit = bw.bit in emit bw 0 32;
  enter_blk bw 11 4; let lty = ref (-1) in Array.iter (fun (ty, bits, u) -> if ty <> !lty then (reci bw 1 [ty]; lty := ty); if u then reci bw 3 [] else sconst64 bw bits) consts;
  if !lty <> ty_i32 then reci bw 1 [ty_i32]; let mdb = [|0;1;2;4;7;8;16;31;128;2;8;0;4;0;0;f.threads|] in
  for i = 0 to md_cnt - 1 do sconst64 bw (Int64.of_int (if i < 16 then mdb.(i) else i - 16)) done; exit_blk bw; enter_blk bw 15 4;
  let pname p = if p < f.n_ro then Printf.sprintf "in%d" p else if p < nbuf then (if nbuf - f.n_ro = 1 then "out" else Printf.sprintf "out%d" (p - f.n_ro)) else [|"gid";"tgid";"tid"|].(p - nbuf) in
  let all_s = Array.init (33 + npar) (fun i -> if i < 33 then k_md_fixed.(i) else pname (i - 33)) in
  let lbits = Array.fold_left (fun a s -> a + vbr6_bits (String.length s)) 0 all_s and cbytes = Array.fold_left (fun a s -> a + String.length s) 0 all_s in let lbytes = 4 * ((lbits + 31) lsr 5) in
  emit bw 2 bw.w; vbr_i bw 4 5; emit bw 1 1; vbr_i bw 35 8; emit bw 0 1; emit bw 2 3; vbr_i bw 6 5; emit bw 0 1; emit bw 2 3; vbr_i bw 6 5; emit bw 0 1; emit bw 5 3;
  emit bw 4 bw.w; vbr_i bw (Array.length all_s) 6; vbr_i bw lbytes 6; vbr_i bw (lbytes + cbytes) 6; align32 bw;
  Array.iter (fun s -> vbr_i bw (String.length s) 6) all_s; align32 bw; Array.iter (raw_str bw) all_s; align32 bw;
  for i = 0 to md_cnt - 1 do reci bw 2 [ty_i32; md_base + i] done; reci bw 2 [kptr_ty; kval_id];
  let vals = 34 + npar in let fn_md = 33 + npar + md_cnt + 1 in
  Array.iteri (fun i fv -> reci bw 3 [vals + (if i = 0 then 1 else 4); 1 + i; vals + fv]) [|3;2;7;7;7;8;5;6|];
  reci bw 3 [9]; reci bw 3 [vals+9; vals+10; vals+11]; reci bw 3 [10; vals+12; vals+13; vals+14]; reci bw 3 [];
  for p = 0 to npar - 1 do let omd = vals + 16 + p and nmd = 33 + p + 1 in
    if p < nbuf then (let bty = f.buf_tys.(p) in let sz, tn = if bty=ty_gi8 then (vals+1, 28) else if bty=ty_gi16 then (vals+2, 29) else if bty=ty_gi32 then (vals+3, 21) else (vals+5, 30) in
      reci bw 3 [omd; 11; 12; omd; vals+1; (if p < f.n_ro then 13 else 14); 15; vals+1; 16; sz; 17; sz; 18; tn; 19; nmd])
    else reci bw 3 [omd; 22 + (p - nbuf); 18; 21; 19; nmd] done;
  let args_idx = fn_md + 12 in let list_idx = args_idx + npar in
  reci bw 3 (List.init npar (fun p -> args_idx + p + 1)); reci bw 3 [25; vals + 15]; reci bw 3 [fn_md; fn_md + 12; list_idx + 1; list_idx + 2];
  List.iter (fun (nm, l) -> srec bw 4 nm; reci bw 10 l) [("llvm.module.flags", List.init 8 (fun i -> fn_md + i)); ("air.compile_options", [fn_md + 8]); ("air.version", [fn_md + 9]); ("air.language_version", [fn_md + 10]); ("air.kernel", [list_idx + 2])];
  exit_blk bw; let fn_word = bw.bit lsr 5 in enter_blk bw 12 4; reci bw 1 [f.n_bb];
  let cvid = ref f_reg and res_v v = match v.kind with 0->v.idx | 1->ng+v.idx | 2->c_base+v.idx | 3->a_base+v.idx | _->f_reg+v.idx in
  Array.iter (fun ins -> let ops = Array.to_list (Array.map (function
    | Lit x -> Int64.(logand (of_int x) 0xFFFFFFFFL) | Rel v -> let d = !cvid - res_v v in if d <= 0 then failwith (f.name ^ ": rel"); Int64.of_int d
    | Dest b -> Int64.of_int f.bb_ord.(b) | Incom v -> zz64 (Int64.of_int (!cvid - res_v v))
    | Callee id -> Int64.of_int (!cvid - (ng + id)) | Sig id -> Int64.of_int (ty_base + id)) ins.ops) in rec64 bw ins.opc ops; if ins.rty <> ty_void then incr cvid) insts;
  exit_blk bw; patch32 bw vst_bit (bw.bit lsr 5); enter_blk bw 14 4; reci bw 3 [kval_id; fn_word]; exit_blk bw; exit_blk bw;
  let st_s = Buffer.contents strtab in enter_blk bw 23 3; emit bw 2 bw.w; vbr_i bw 2 5; emit bw 1 1; vbr_i bw 1 8; emit bw 0 1; emit bw 5 3;
  emit bw 4 bw.w; vbr_i bw (String.length st_s) 6; align32 bw; raw_str bw st_s; align32 bw; exit_blk bw;
  let rbytes = bw.bit lsr 3 in let tot = (20 + rbytes + 15) land (lnot 15) in let out = Bytes.make tot '\x00' in
  Array.iteri (fun i x -> for j = 0 to 3 do Bytes.set_uint8 out (i*4+j) ((x lsr (8*j)) land 255) done) [| 0x0B17C0DE; 0; 20; rbytes; 0xFFFFFFFF |]; Bytes.blit bw.buf 0 out 20 rbytes; (f.name, out, sha256 out)
let emit_mtlb path kernels =
  let buf = Buffer.create 65536 in let u8 x = Buffer.add_char buf (Char.chr (x land 255)) in let u16 x = u8 x; u8 (x lsr 8) in let u32 x = u16 x; u16 (x lsr 16) in let u64 x = u32 x; u32 (x lsr 32) in
  let nk = List.length kernels and elen = List.fold_left (fun a (nm, _, _) -> a + 118 + String.length nm) 0 kernels and blen = List.fold_left (fun a (_, bc, _) -> a + Bytes.length bc) 0 kernels in
  let rlen = nk * 8 in let pub = 96 + elen in let priv = pub + rlen in let code = priv + rlen in
  Buffer.add_string buf "MTLB"; List.iter u16 [0x8001; 2; 9; 0x8100; 26; 0]; List.iter u64 [code + blen; 88; elen; pub; rlen; priv; rlen; code; blen]; u32 nk;
  let rc = ref 0 and bc_off = ref 0 in List.iter (fun (nm, bc, dg) -> let nl = String.length nm + 1 in u32 (117 + nl);
    Buffer.add_string buf "NAME"; u16 nl; Buffer.add_string buf nm; u8 0; Buffer.add_string buf "TYPE"; u16 1; u8 2; Buffer.add_string buf "HASH"; u16 32; Buffer.add_bytes buf dg;
    Buffer.add_string buf "MDSZ"; u16 8; u64 (Bytes.length bc); Buffer.add_string buf "OFFT"; u16 24; u64 !rc; u64 !rc; u64 !bc_off;
    Buffer.add_string buf "VERS"; List.iter u16 [8; 2; 8; 4; 0]; Buffer.add_string buf "ENDT"; rc := !rc + 8; bc_off := !bc_off + Bytes.length bc) kernels;
  Buffer.add_string buf "ENDT"; for _ = 1 to 2 * nk do u32 4; Buffer.add_string buf "ENDT" done;
  List.iter (fun (_, bc, _) -> Buffer.add_bytes buf bc) kernels; let oc = open_out_bin path in Buffer.output_buffer oc buf; close_out oc
let () = emit_mtlb Sys.argv.(1) (List.map serialize_bc [ build_round_reset (); build_gif_scan (); build_scan_counts (); build_lzw_deframe (); build_lzw_decode (); build_canvas_roll (); build_haar_cca3 (); build_stream_layout (); build_pack_streams (); build_clodtok_viterbi (); build_scan_spans (); build_clodtok_emit () ])
