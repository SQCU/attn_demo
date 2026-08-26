(**
 * Executable specification for literal metadata/coefficient lowering.
 * Production tensors, offsets, kernels, and arenas implement this reduction;
 * Python object structure has no independent semantic authority.
 *)

type scalar = real
type hidden = real vector
type address = int vector

type coefficient =
  { address : address
  , validCount : int
  , values : scalar vector
  }

type metadata =
  { image : hidden list
  , intrinsicSparsity : hidden list
  , realizedGraph : hidden list
  }

type coefficientSpan =
  { metadata : metadata
  , coefficients : coefficient list
  }

type affine =
  { weight : real vector vector
  , bias : real vector
  }

fun dot (left, right) =
  Vector.foldl op+ 0.0
    (Vector.tabulate
      (Vector.length left,
       fn index => Vector.sub (left, index) * Vector.sub (right, index)))

fun dense ({weight, bias} : affine) input =
  Vector.mapi
    (fn (row, offset) => offset + dot (Vector.sub (weight, row), input))
    bias

fun padH hiddenDim input =
  Vector.tabulate
    (hiddenDim,
     fn index =>
       if index < Vector.length input then Vector.sub (input, index) else 0.0)

fun prefix count input =
  Vector.tabulate (count, fn index => Vector.sub (input, index))

type coefficientAffines =
  { hiddenDim : int
  , embedding : affine
  , unembedding : affine
  }

fun embedCoefficient
      ({hiddenDim, embedding, ...} : coefficientAffines)
      ({values, ...} : coefficient) =
  dense embedding (padH hiddenDim values)

fun unembedCoefficient
      ({unembedding, ...} : coefficientAffines)
      ({address, validCount, ...} : coefficient)
      hidden =
  { address = address
  , validCount = validCount
  , values = prefix validCount (dense unembedding hidden)
  }

fun autoembedCoefficient affines coefficient =
  unembedCoefficient affines coefficient
    (embedCoefficient affines coefficient)

fun lowerMetadata ({image, intrinsicSparsity, realizedGraph} : metadata) =
  image @ intrinsicSparsity @ realizedGraph

fun lowerSpan affines ({metadata, coefficients} : coefficientSpan) =
  lowerMetadata metadata @ List.map (embedCoefficient affines) coefficients

fun lowerDocument affines spans =
  List.concat (List.map (lowerSpan affines) spans)

(** Basis operations are selected before model execution.  They are exterior
 * function products, never tags or inferred branches in the model. *)
type 'signal basisFunctionProduct =
  { analyze : 'signal -> coefficientSpan list
  , synthesize : coefficientSpan list -> 'signal
  , measure : coefficientSpan list * coefficientSpan list ->
              (string * real vector) list
  , publishSelectedArtifacts : coefficientSpan list * coefficientSpan list -> unit
  }

type sharedAutoencoder =
  { affines : coefficientAffines
  , encode : hidden list -> hidden list
  , decode : hidden list -> hidden list
  }

fun autoencodeDocument
      ({affines, encode, decode} : sharedAutoencoder)
      spans =
  decode (encode (lowerDocument affines spans))

fun autoembedSpans affines spans =
  List.map
    (fn {metadata, coefficients} =>
      { metadata = metadata
      , coefficients = List.map (autoembedCoefficient affines) coefficients
      })
    spans

type policyOutput =
  { policyCoordinates : real vector
  , target : coefficientSpan list
  , reconstruction : coefficientSpan list
  }

fun measureEveryOutput measure outputs =
  List.map
    (fn {target, reconstruction, ...} => measure (target, reconstruction))
    outputs

(** There is no distinguished public output, scale-only evaluator, or
 * unmeasured loss-bearing path in this reduction. *)
