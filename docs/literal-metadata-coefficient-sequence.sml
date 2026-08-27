(**
 * Executable specification for literal metadata/coefficient lowering.
 * Production tensors, offsets, kernels, and arenas implement this reduction;
 * Python object structure has no independent semantic authority.
 *)

type scalar = real
type hidden = real vector
type address = int vector
type ordinal = IntInf.int

(** Geometry is ragged inside metadata_img.  It is not a fourth header.
 * axisRecordCount counts refinable domain/support axes only.
 * temporalAxisCount partitions those axes: [0,T) temporal, [T,R) spatial.
 * Every geometry has R > 0 and 0 <= T <= R; these are source-declared
 * support roles, never modality tags.
 * runtimeScalarCount is coefficient codomain/value width.  A real basis has
 * C scalar lanes and an interleaved complex basis has 2C; neither source
 * channels nor scalar lanes become axes, Morton digits, or graph branches. *)
type geometryPrologue =
  { axisRecordCount : int
  , temporalAxisCount : int
  , refinementStageCount : int
  , scheduleEventCount : int
  , bodyCoefficientRowCount : int
  , completeCoefficientRowCount : int
  , runtimeScalarCount : int
  , rootSpanCount : int
  , intrinsicTokenCount : int
  , realizedTokenCount : int
  , normalizationLog2Q16 : int
  }

type refinementAxis =
  { extent : int
  , originNumerator : int
  , originDenominator : int
  , spacingNumerator : int
  , spacingDenominator : int
  , digitRadices : int list
  , boundaryOperands : int list
  }

type refinementEvent =
  { axisOrdinal : int
  , axisDigitOrdinal : int
  , radix : int
  }

type refinementStage = refinementEvent list
type refinementSchedule = refinementStage list
type digitTuple = int list
type mortonPath = digitTuple list
type temporalPrecedenceKey = ordinal list

type causalRootIdentity =
  { localRootPosition : int
  , sourceRootOrdinal : ordinal
  }

type temporalKeyDigit =
  { localRootPosition : int
  , temporalAxisOrdinal : int
  , value : ordinal
  }

type causalRootTable =
  { roots : causalRootIdentity list
  , temporalKeyDigits : temporalKeyDigit list
  }

type geometry =
  { prologue : geometryPrologue
  , axes : refinementAxis list
  , schedule : refinementSchedule
  , rootSpans : causalRootTable
  }

type supportAxisPartition =
  { temporal : refinementAxis list
  , spatial : refinementAxis list
  }

fun splitAt (0, values) = ([], values)
  | splitAt (_, []) = ([], [])
  | splitAt (count, value :: rest) =
      let
        val (prefixValues, suffixValues) = splitAt (count - 1, rest)
      in
        (value :: prefixValues, suffixValues)
      end

fun supportAxisPartition
      ({prologue = {temporalAxisCount, ...}, axes, ...} : geometry) =
  let
    val (temporal, spatial) = splitAt (temporalAxisCount, axes)
  in
    { temporal = temporal, spatial = spatial }
  end

(** Production packs node paths with node->stage and stage->digit offsets. *)
type packedPaths =
  { nodeStageOffsets : int vector
  , stageDigitOffsets : int vector
  , digitValues : int vector
  }

type packedDigitTuples =
  { tupleOffsets : int vector
  , digitValues : int vector
  }

(** Present children are CSR edges.  Logical digits are never renumbered when
 * a rectangular boundary omits siblings.  There is no successor bitmask and
 * no parent-by-maximum-arity materialization. *)
type refinementGraph =
  { rootSpans : causalRootTable
  , schedule : refinementSchedule
  , nodeRootSpanPositions : int vector
  , nodePaths : packedPaths
  , nodeStages : int vector
  , nodeMortonOrdinals : ordinal vector
  , parentPositions : int vector
  , childOffsets : int vector
  , childPositions : int vector
  , edgeDigits : packedDigitTuples
  , coefficientNodePositions : int vector
  , descendantFrontierStages : int vector
  , descendantFrontierFirsts : int vector
  , descendantFrontierLimits : int vector
  , descendantFrontierOffsets : int vector
  }

fun branchCount stage =
  List.foldl
    (fn ({radix, ...} : refinementEvent, count) =>
      count * IntInf.fromInt radix)
    (IntInf.fromInt 1)
    stage

fun axisOrdinals axisCount =
  let
    fun enumerate (ordinal, values) =
      case Int.compare (ordinal, axisCount) of
          EQUAL => List.rev values
        | LESS => enumerate (ordinal + 1, ordinal :: values)
        | GREATER => List.rev values
  in
    enumerate (0, [])
  end

fun synchronizedDyadicStage axisCount axisDigitOrdinal =
  List.map
    (fn axisOrdinal =>
      { axisOrdinal = axisOrdinal
      , axisDigitOrdinal = axisDigitOrdinal
      , radix = 2
      })
    (axisOrdinals axisCount)

val threeAxisBranchCount = branchCount (synchronizedDyadicStage 3 0)
val fourAxisBranchCount = branchCount (synchronizedDyadicStage 4 0)
val seventeenAxisBranchCount = branchCount (synchronizedDyadicStage 17 0)
val twoHundredThirtyOneAxisBranchCount =
  branchCount (synchronizedDyadicStage 231 0)

(** Three refinable time coordinates plus 24 refinable space coordinates are
 * exactly 27 axes.  Fourteen channels remain the width of coefficient.values.
 * The synchronized branch count is 2^27, never 41 axes or 2^41. *)
val threeTimeTwentyFourSpaceAxisCount = 3 + 24
val fourteenChannelValueWidth = 14
val threeTimeTwentyFourSpaceBranchCount =
  branchCount
    (synchronizedDyadicStage threeTimeTwentyFourSpaceAxisCount 0)

(** An imminent two-time/two-space source is the ordinary R = 4, T = 2
 * instance.  Temporal rank changes root availability keys; it does not
 * remove either temporal coordinate from the four-axis Morton path. *)
val twoTimeTwoSpaceAxisCount = 2 + 2
val twoTimeTwoSpaceTemporalAxisCount = 2
val twoTimeTwoSpaceBranchCount =
  branchCount (synchronizedDyadicStage twoTimeTwoSpaceAxisCount 0)

fun digitTupleRank (stage, digits) =
  let
    fun rank ([], [], value) = value
      | rank
          (({radix, ...} : refinementEvent) :: events,
           digit :: rest,
           value) =
          rank
            (events,
             rest,
             value * IntInf.fromInt radix + IntInf.fromInt digit)
  in
    rank (stage, digits, IntInf.fromInt 0)
  end

fun mortonPrefixRank (schedule, path) =
  let
    fun rank ([], [], value) = value
      | rank (stage :: stages, digits :: rest, value) =
          rank
            (stages,
             rest,
             value * branchCount stage + digitTupleRank (stage, digits))
  in
    rank (schedule, path, IntInf.fromInt 0)
  end

fun dropStages (0, stages) = stages
  | dropStages (_, []) = []
  | dropStages (count, _ :: rest) = dropStages (count - 1, rest)

fun takeStages (0, _) = []
  | takeStages (_, []) = []
  | takeStages (count, stage :: rest) =
      stage :: takeStages (count - 1, rest)

fun stageProduct stages =
  List.foldl
    (fn (stage, count) => count * branchCount stage)
    (IntInf.fromInt 1)
    stages

type descendantInterval = { first : ordinal, limit : ordinal }

fun completeDescendantInterval levelOffset schedule path laterStage =
  let
    val depth = List.length path
    val prefixSchedule = takeStages (depth, schedule)
    val suffixSchedule =
      takeStages (laterStage - depth, dropStages (depth, schedule))
    val count = stageProduct suffixSchedule
    val first =
      levelOffset + mortonPrefixRank (prefixSchedule, path) * count
  in
    { first = first, limit = first + count }
  end

(** The four values above are exactly 8, 16, 131072, and 2^231.  The same
 * functions apply
 * when axes exhaust at different stages because the later stage records
 * simply omit exhausted axes.  Bounded-domain valid descendant counts replace
 * stageProduct without changing the prefix interval law. *)

type coefficient =
  { address : address
  , refinementStage : int
  , mortonPath : mortonPath
  , graphNodePosition : int
  , validCount : int
  , values : scalar vector
  }

(** validCount and values are codomain lanes.  They do not contribute digits
 * to address, refinementGraph, branchCount, or Morton ordering. *)

type edgeField =
  { edgePositions : int vector
  , logCriticalEpsilon : scalar vector
  , positiveTransitionPrecision : scalar vector
  }

type codecRateExample =
  { sampledLogEpsilon : scalar
  , completeGraph : refinementGraph
  , mandatoryNodePositions : int list
  , retainedCoefficientNodePositions : int list
  , donorCoefficientDistortion : scalar vector
  }

fun containsInt value values =
  case values of
      [] => false
    | candidate :: rest =>
        case Int.compare (value, candidate) of
            EQUAL => true
          | _ => containsInt value rest

fun insertInt value values =
  case containsInt value values of
      true => values
    | false => value :: values

fun closeNodeAncestors parentPositions node positions =
  case Int.compare (node, 0) of
      LESS => positions
    | _ =>
        closeNodeAncestors
          parentPositions
          (Vector.sub (parentPositions, node))
          (insertInt node positions)

fun ancestorClosure
      ({parentPositions, ...} : refinementGraph)
      nodePositions =
  List.foldl
    (fn (node, closed) => closeNodeAncestors parentPositions node closed)
    []
    nodePositions

(** One Boolean target is constructed for every present CSR edge.  Closing
 * mandatory and donor-preserved coefficient nodes upward makes a positive
 * child imply a present parent by construction. *)
fun presentEdgeTargets
      (graph as {childPositions, ...} : refinementGraph)
      mandatoryNodePositions
      retainedCoefficientNodePositions =
  let
    val closed =
      ancestorClosure
        graph
        (mandatoryNodePositions @ retainedCoefficientNodePositions)
  in
    Vector.map (fn child => containsInt child closed) childPositions
  end

(** The production implementation supplies the complete graph record above;
 * this curried signature records exact causal visibility without a modality
 * tag or a callable bundle.  The prefix ends at the accepted parent and never
 * contains the candidate child, a descendant, a later root, or its label. *)
type epsilonZTCEstimator =
  hidden list -> scalar -> refinementGraph -> int vector -> edgeField

fun estimatePresentEdges
      estimator
      causalPrefix
      sampledLogEpsilon
      graph
      candidateEdgePositions =
  estimator causalPrefix sampledLogEpsilon graph candidateEdgePositions

type realizedEdgeSelection =
  { acceptedNodePositions : int list
  , rejectedPrefixPositions : int list
  }

type occupiedDescendantInterval =
  { refinementStage : int
  , first : int
  , limit : int
  }

fun rootNodePositions ({parentPositions, ...} : refinementGraph) =
  List.filter
    (fn position => Vector.sub (parentPositions, position) < 0)
    (List.tabulate (Vector.length parentPositions, fn position => position))

(** Edges are in parent-major CSR order.  A proposal is considered only when
 * its parent is already accepted, so the realized set is ancestor-closed and
 * descendants below the first negative edge never enter the frontier. *)
fun realizePresentEdges
      (graph as {parentPositions, childPositions, ...} : refinementGraph)
      proposedKeeps =
  let
    fun realize (edgePosition, (accepted, rejected)) =
      let
        val child = Vector.sub (childPositions, edgePosition)
        val parent = Vector.sub (parentPositions, child)
      in
        case
          ( containsInt parent accepted
          , Vector.sub (proposedKeeps, edgePosition)
          ) of
            (true, true) => (insertInt child accepted, rejected)
          | (true, false) => (accepted, child :: rejected)
          | _ => (accepted, rejected)
      end
    val edgePositions =
      List.tabulate (Vector.length childPositions, fn position => position)
    val (accepted, rejected) =
      List.foldl
        realize
        (rootNodePositions graph, [])
        edgePositions
  in
    { acceptedNodePositions = accepted
    , rejectedPrefixPositions = rejected
    }
  end

fun occupiedDescendantIntervals
      ({ descendantFrontierStages
       , descendantFrontierFirsts
       , descendantFrontierLimits
       , descendantFrontierOffsets
       , ...
       } : refinementGraph)
      nodePosition =
  let
    val firstRow = Vector.sub (descendantFrontierOffsets, nodePosition)
    val limitRow = Vector.sub (descendantFrontierOffsets, nodePosition + 1)
  in
    List.tabulate
      (limitRow - firstRow,
       fn local =>
         let
           val row = firstRow + local
         in
           { refinementStage = Vector.sub (descendantFrontierStages, row)
           , first = Vector.sub (descendantFrontierFirsts, row)
           , limit = Vector.sub (descendantFrontierLimits, row)
           }
         end)
  end

(** These intervals are removed from the source read plan before transfer,
 * coefficient embedding, sequence allocation, or attention construction. *)
fun rejectedDescendantIntervals graph proposedKeeps =
  let
    val {rejectedPrefixPositions, ...} =
      realizePresentEdges graph proposedKeeps
  in
    List.concat
      (List.map
        (occupiedDescendantIntervals graph)
        rejectedPrefixPositions)
  end

type metadata =
  { image : hidden list
  , intrinsicSparsity : hidden list
  , realizedGraph : hidden list
  }

type rootedCoefficient =
  { temporalPrecedenceKey : temporalPrecedenceKey
  , sourceRootOrdinal : ordinal
  , coefficient : coefficient
  }

type basisDocument =
  { metadata : metadata
  , graph : refinementGraph
  , coefficients : rootedCoefficient list
  }

fun compareOrdinalLists ([], []) = EQUAL
  | compareOrdinalLists ([], _ :: _) = LESS
  | compareOrdinalLists (_ :: _, []) = GREATER
  | compareOrdinalLists (left :: leftRest, right :: rightRest) =
      case IntInf.compare (left, right) of
          EQUAL => compareOrdinalLists (leftRest, rightRest)
        | order => order

fun compareAddressVectors (left, right) =
  let
    val common = Int.min (Vector.length left, Vector.length right)
    fun compareAt position =
      case Int.compare (position, common) of
          EQUAL => Int.compare (Vector.length left, Vector.length right)
        | _ =>
            case Int.compare
              (Vector.sub (left, position), Vector.sub (right, position)) of
                EQUAL => compareAt (position + 1)
              | order => order
  in
    compareAt 0
  end

fun insertBy compare value values =
  case values of
      [] => [value]
    | head :: rest =>
        case compare (value, head) of
            GREATER => head :: insertBy compare value rest
          | _ => value :: values

fun stableSortBy compare values =
  List.foldr (fn (value, ordered) => insertBy compare value ordered) [] values

fun compareRootedCoefficients
      schedule
      ({ temporalPrecedenceKey = leftKey
       , sourceRootOrdinal = leftOrdinal
       , coefficient =
           { refinementStage = leftStage
           , mortonPath = leftPath
           , address = leftAddress
           , ...
           }
       } : rootedCoefficient,
       { temporalPrecedenceKey = rightKey
       , sourceRootOrdinal = rightOrdinal
       , coefficient =
           { refinementStage = rightStage
           , mortonPath = rightPath
           , address = rightAddress
           , ...
           }
       } : rootedCoefficient) =
  case compareOrdinalLists (leftKey, rightKey) of
      EQUAL =>
        case Int.compare (leftStage, rightStage) of
            EQUAL =>
              case IntInf.compare (leftOrdinal, rightOrdinal) of
                  EQUAL =>
                    let
                      val stageSchedule = takeStages (leftStage, schedule)
                    in
                      case IntInf.compare
                        ( mortonPrefixRank (stageSchedule, leftPath)
                        , mortonPrefixRank (stageSchedule, rightPath)
                        ) of
                          EQUAL =>
                            compareAddressVectors (leftAddress, rightAddress)
                        | order => order
                    end
                | order => order
          | order => order
    | order => order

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
      ({ address
       , refinementStage
       , mortonPath
       , graphNodePosition
       , validCount
       , ...
       } : coefficient)
      hidden =
  { address = address
  , refinementStage = refinementStage
  , mortonPath = mortonPath
  , graphNodePosition = graphNodePosition
  , validCount = validCount
  , values = prefix validCount (dense unembedding hidden)
  }

fun autoembedCoefficient affines coefficient =
  unembedCoefficient affines coefficient
    (embedCoefficient affines coefficient)

fun headerRVQTokens ({image, intrinsicSparsity, realizedGraph} : metadata) =
  image @ intrinsicSparsity @ realizedGraph

fun takePrefix count values =
  if count <= 0 then []
  else
    case values of
        [] => []
      | value :: rest => value :: takePrefix (count - 1) rest

fun headerRVQTokensAtRate
      intrinsicCount
      realizedCount
      ({image, intrinsicSparsity, realizedGraph} : metadata) =
  image
  @ takePrefix intrinsicCount intrinsicSparsity
  @ takePrefix realizedCount realizedGraph

fun bodyCoefficientEmbeddings affines rootedCoefficients =
  List.map
    (fn ({coefficient, ...} : rootedCoefficient) =>
      embedCoefficient affines coefficient)
    rootedCoefficients

(** The header occurs once.  A temporal key names one availability class;
 * equal-key roots share the stage-major frontier.  Consequently stage is
 * compared before stable root ordinal, and every stage under an earlier key
 * remains before the first stage under a later key. *)
fun lowerDocument
      affines
      ({schedule, ...} : geometry)
      ({metadata, coefficients, ...} : basisDocument) =
  headerRVQTokens metadata
  @ bodyCoefficientEmbeddings
      affines
      (stableSortBy (compareRootedCoefficients schedule) coefficients)

fun ordinaryLowerTriangularVisibility queryPosition keyPosition =
  case Int.compare (keyPosition, queryPosition) of
      GREATER => false
    | _ => true

(** Temporal-key order linearizes data availability; stage-major order across
 * equal-key roots linearizes every graph parent edge; root ordinal and Morton
 * rank order only incomparable nodes in one available frontier.  Therefore
 * the predicate above admits no later availability key or descendant as a key
 * for an earlier query. *)

(** Analysis, synthesis, measurement, donor, and presentation are selected
 * before this reduction is called.  No source-kind or modality sentinel is a
 * geometry field, span field, sequence token, or model dispatch operand. *)

fun autoencodeDocument affines encode decode geometry document =
  decode (encode (lowerDocument affines geometry document))

fun autoembedDocument
      affines
      ({metadata, graph, coefficients} : basisDocument) =
  { metadata = metadata
  , graph = graph
  , coefficients =
      List.map
        (fn {temporalPrecedenceKey, sourceRootOrdinal, coefficient} =>
          { temporalPrecedenceKey = temporalPrecedenceKey
          , sourceRootOrdinal = sourceRootOrdinal
          , coefficient = autoembedCoefficient affines coefficient
          })
        coefficients
  }

type policyOutput =
  { policyCoordinates : real vector
  , target : basisDocument
  , reconstruction : basisDocument
  }

fun measureEveryOutput measure outputs =
  List.map
    (fn {target, reconstruction, ...} => measure (target, reconstruction))
    outputs

(** There is no distinguished public output, refinement-depth-only evaluator, or
 * unmeasured loss-bearing path in this reduction. *)
