(**
 * Executable specification for literal metadata/coefficient lowering.
 * Production tensors, offsets, kernels, and arenas implement this reduction;
 * Python object structure has no independent semantic authority.
 *)

type scalar = real
type hidden = real vector
type address = int vector
type ordinal = IntInf.int

datatype epsilonSupportNormalization = DocumentCoefficientRowL2RMSV1
datatype coefficientPreconditioning =
  EDMPopulationRootMeanSquareByStatisticalClassAndResolutionBandV1

type coefficientPopulationSigma =
  { statisticalClass : int
  , resolutionBand : int
  , sigma : scalar
  }

(** Both literals and the sparse table are selected by every imported source
 * configuration and retained verbatim in the checkpoint training contract.
 * Document support RMS belongs only to epsilon/ZTC.  Network c_in/c_out comes
 * only from the uncentered population RMS row selected by an explicit
 * source-declared statistical-class/resolution-band pair. *)
type taskBasisSourceContract =
  { epsilonSupportNormalization : epsilonSupportNormalization
  , coefficientPreconditioning : coefficientPreconditioning
  , coefficientPopulationSigmas : coefficientPopulationSigma list
  }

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
  , sourceSynthesisRowCount : int
  , intrinsicTokenCount : int
  , realizedTokenCount : int
  , supportRMSLog2Q16 : int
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

(** Finite-product sources declare temporal buffering in block coordinates.
 * This one-axis reduction is mapped over all [0,T) axes; spatial block
 * coordinates [T,R) pass through unchanged. The availability endpoint is an
 * exclusive source-sample coordinate, while localBlockCoordinate remains a
 * Morton coordinate inside the buffered root. *)
type finiteProductTemporalRootAxis =
  { blockCoordinate : int
  , rootBlockExtent : int
  , analysisBlockExtent : int
  , documentSampleExtent : int
  }

type finiteProductTemporalRootPlacement =
  { epochCoordinate : int
  , localBlockCoordinate : int
  , availabilityEndpoint : ordinal
  }

fun finiteProductTemporalRootPlacement
      ({ blockCoordinate
       , rootBlockExtent
       , analysisBlockExtent
       , documentSampleExtent
       } : finiteProductTemporalRootAxis) =
  let
    val epochCoordinate = blockCoordinate div rootBlockExtent
    val endpoint =
      Int.min
        ( (epochCoordinate + 1) * rootBlockExtent * analysisBlockExtent
        , documentSampleExtent)
  in
    { epochCoordinate = epochCoordinate
    , localBlockCoordinate = blockCoordinate mod rootBlockExtent
    , availabilityEndpoint = IntInf.fromInt endpoint
    }
  end

fun finiteProductTemporalRootKey placements =
  List.map
    (fn ({availabilityEndpoint, ...} : finiteProductTemporalRootPlacement) =>
      availabilityEndpoint)
    placements

fun finiteProductRefinementCoordinate placements spatialBlockCoordinates =
  List.map
    (fn ({localBlockCoordinate, ...} : finiteProductTemporalRootPlacement) =>
      localBlockCoordinate)
    placements
  @ spatialBlockCoordinates

(** These are exact integer operands inside metadata_img.  The source-selected
 * synthesis functional assigns their meaning before lowering; localRecordTag
 * only parses that already selected grammar and may not select a source,
 * model path, basis, projection, metric, or evaluator. *)
type sourceSynthesisOperandRow =
  { localRecordTag : int
  , integerOperands : int vector
  }

type geometry =
  { prologue : geometryPrologue
  , axes : refinementAxis list
  , schedule : refinementSchedule
  , sourceSynthesisRows : sourceSynthesisOperandRow list
  }

(** This is the exact integer metadata_img relation recovered from its RVQ
 * identifiers. Production stores the compact fields above as ragged integer
 * rows; the structured record is their literal parse, not another authority.
 * Root identities, temporal availability keys, occupied paths, and CSR edges
 * remain in refinementGraph. They are generated execution relations, never
 * one neural metadata row per root, key digit, node, or edge. *)
type coefficientOrderingMetadata =
  { orderingVersion : int
  , coefficientsPerPatch : int
  , patchPackingVersion : int
  , selectedIntervalPayloadVersion : int
  , selectedCompleteRowIntervals : (int * int) list
  }

(** Ordering version 1 names the comparator below and the geometry's exact
 * mixed-radix axis/event schedule. Intervals are (first ordinal, count) in
 * complete Morton order, transported with exact integer residual framing.
 * Payload version 3 stores (start - previousEnd, count - 1); previousEnd
 * starts at zero per document. The parse below recovers the same intervals. *)
fun decodeSelectedIntervals payload =
  let
    fun loop _ [] = []
      | loop previousEnd ((gap, countMinusOne)::rest) =
          let val start = previousEnd + gap
              val count = countMinusOne + 1
          in (start, count)::loop (start + count) rest end
  in loop 0 payload end

type decodedMetadataImage =
  { geometry : geometry
  , coefficientOrdering : coefficientOrderingMetadata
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
 * exactly 27 axes.  Fourteen channels remain the width of a coefficient's
 * value vector.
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

(** These four values are the immediate axis-signature coverage.  They are
 * data supplied to the same reduction, never modality constructors. *)
type axisSignature =
  { temporalAxisCount : int
  , nonTemporalSupportAxisCount : int
  }

fun totalAxisCount
      ({temporalAxisCount, nonTemporalSupportAxisCount} : axisSignature) =
  temporalAxisCount + nonTemporalSupportAxisCount

fun synchronizedSignatureBranchCount axisSignature =
  branchCount (synchronizedDyadicStage (totalAxisCount axisSignature) 0)

val twoTimeTwoSupport : axisSignature =
  { temporalAxisCount = 2, nonTemporalSupportAxisCount = 2 }
val oneTimeTwoSupport : axisSignature =
  { temporalAxisCount = 1, nonTemporalSupportAxisCount = 2 }
val oneTime : axisSignature =
  { temporalAxisCount = 1, nonTemporalSupportAxisCount = 0 }
val oneSupport : axisSignature =
  { temporalAxisCount = 0, nonTemporalSupportAxisCount = 1 }

val twoTimeTwoSupportBranchCount =
  synchronizedSignatureBranchCount twoTimeTwoSupport
val oneTimeTwoSupportBranchCount =
  synchronizedSignatureBranchCount oneTimeTwoSupport
val oneTimeBranchCount = synchronizedSignatureBranchCount oneTime
val oneSupportBranchCount = synchronizedSignatureBranchCount oneSupport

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

datatype coefficientProjectionFamily = CoarsestProjection | RefinedProjection

fun coefficientProjectionFamilyForStage 0 = CoarsestProjection
  | coefficientProjectionFamilyForStage _ = RefinedProjection

type coefficientRowLayout =
  { address : address
  , refinementStage : int
  , mortonPath : mortonPath
  , graphNodePosition : int
  , statisticalClass : int
  , resolutionBand : int
  , validCount : int
  }

type coefficient = coefficientRowLayout * scalar vector

fun coefficientLayout ((layout, _) : coefficient) = layout
fun coefficientValues ((_, values) : coefficient) = values

(** Stable complete-row positions are the only value-request coordinate.
 * Source planning constructs completeCoefficientLayout without reading the
 * coefficient payload.  After selection, the source-selected named
 * materializer returns values aligned with precisely the requested positions.
 * Decoder and metric spans may issue the same request later for the stable
 * complete-row positions they own. *)
type coefficientValueRequest =
  { completeCoefficientRowPositions : int vector }

type requestedCoefficientValues =
  { completeCoefficientRowPositions : int vector
  , values : scalar vector vector
  }

fun materializeRequestedCoefficientRows
      completeCoefficientLayout
      ({completeCoefficientRowPositions, values} : requestedCoefficientValues) =
  Vector.mapi
    (fn (requestPosition, rowValues) =>
      ( Vector.sub
          ( completeCoefficientLayout
          , Vector.sub (completeCoefficientRowPositions, requestPosition)
          )
      , rowValues
      ))
    values

(** This is the logical per-document projection of the two-field realized
 * policy: coefficientRowBudget is one scalar for this document and
 * completeCoefficientPDF is aligned with every row of the value-free complete
 * layout. The packed implementation stores those scalar budgets in one
 * document-aligned int64 vector and the PDFs in one complete-row-aligned
 * tensor. Uniform, epsilon/ZTC-derived, donor-derived, and composed PDFs are
 * ordinary values of the same type. Neither field contains coefficient
 * values. *)
type coefficientSelectionInput =
  { coefficientRowBudget : int
  , completeCoefficientPDF : scalar vector
  }

(** Budget distributions belong to source preparation, before construction
 * of coefficientSelectionInput. LiteralCoefficientRowBudget is a point mass;
 * UniformIntegerCoefficientRowBudget is inclusive. Realization draws one
 * scalar for every document identity. Neither the distribution
 * nor its replay state is a third field of coefficientSelectionInput. *)
datatype coefficientRowBudgetPreparation =
    LiteralCoefficientRowBudget of int
  | UniformIntegerCoefficientRowBudget of
      { minimum : int
      , maximum : int
      }

type packedDocumentCoefficientRowBudgets = int vector

(** Replay uniforms belong to execution, not to the policy relation. The one
 * repository sampler uses them with the complete row PDF to form a weighted
 * without-replacement order containing every positive-mass complete
 * coefficient-row position exactly once. Zero-mass rows never propose; an
 * all-zero document therefore retains only its mandatory/root floor. *)
type completeCoefficientPDFProposalOrder =
  scalar vector -> scalar vector -> int vector

(** validCount and values are codomain lanes.  They do not contribute digits
 * to address, refinementGraph, branchCount, or Morton ordering.  Statistical
 * class and resolution band are source analysis facts used only to select a
 * population sigma.  The shared model derives its two-family coefficient
 * scatter solely from refinementStage: stage zero is coarsest and every
 * positive stage is refined.  No source-authored projection-family field
 * exists. *)

val float32Tiny = Math.pow (2.0, ~126.0)

fun coefficientRowSquaredL2
      (({validCount, ...}, values) : coefficient) =
  List.foldl
    op+
    0.0
    (List.tabulate
      (validCount,
       fn lane =>
         let
           val value = Vector.sub (values, lane)
         in
           value * value
         end))

(** The denominator counts complete coefficient rows, not scalar lanes.  A
 * real row exposes C live lanes and a complex row exposes 2C interleaved
 * real/imaginary lanes through validCount; capacity padding is excluded. *)
fun documentCoefficientRowL2RMSV1 coefficients =
  case coefficients of
      [] => float32Tiny
    | rows =>
        Real.max
          ( Math.sqrt
              (List.foldl
                 (fn (row, energy) => coefficientRowSquaredL2 row + energy)
                 0.0
                 rows
               / Real.fromInt (List.length rows))
          , float32Tiny
          )

fun epsilonSupportNormalizationScale
      DocumentCoefficientRowL2RMSV1
      coefficients =
  documentCoefficientRowL2RMSV1 coefficients

fun supportRMSLog2Q16 scale =
  Real.round ((Math.ln scale / Math.ln 2.0) * 65536.0)

fun coefficientPopulationSigmaForRow
      populationSigmas
      (({statisticalClass, resolutionBand, ...}, _) : coefficient) =
  let
    val [entry] =
      List.filter
        (fn ({ statisticalClass = candidateClass
             , resolutionBand = candidateBand
             , ...
             } : coefficientPopulationSigma) =>
          candidateClass = statisticalClass
          andalso candidateBand = resolutionBand)
        populationSigmas
  in
    #sigma entry
  end

type edgeField =
  { edgePositions : int vector
  , logCriticalEpsilon : scalar vector
  , positiveTransitionPrecision : scalar vector
  }

(** One packed, device-authored physical cut schedule for the logical ragged
 * edgeField evaluation. Candidate intervals partition every accepted-parent
 * present candidate edge exactly once; key intervals are the bounded
 * parent-visible K/V carriers for those candidates. Materializing several
 * physical calls from this schedule
 * does not create several estimator fields, documents, prefixes, or policies.
 *)
type epsilonZTCCandidateCutSchedule =
  { candidateStarts : int vector
  , candidateStops : int vector
  , keyStarts : int vector
  , keyStops : int vector
  }

type codecRateExample =
  { selection : coefficientSelectionInput
  , rateObserved : bool
  , sampledLogEpsilon : scalar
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

(** Source integer graph relations induce these execution rows but never enter
 * the neural operation.  querySequencePosition is used only by RoPE/mask
 * geometry. visibleKeyStates is the geometry/body prefix ending at the
 * accepted parent; a finite physical context takes the suffix of this list,
 * never a query-ordinal-relative slice which can exclude the parent.  It
 * contains no sparsity-field token, candidate child, descendant, later root,
 * or edge label. *)
type censoredEdgeQuery =
  { edgePosition : int
  , querySequencePosition : ordinal
  , parentState : hidden
  , visibleKeyStates : hidden list
  }

type epsilonZTCEstimator = censoredEdgeQuery list -> edgeField

(** Physical packing and induced causal position are different coordinates.
 * Candidate events omitted from the censored K/V stream leave holes in the
 * latter.  A finite local-attention envelope therefore searches same-document
 * physical rows by induced position; it never subtracts an induced ordinal
 * from a physical row index. *)
type censoredKeyRow =
  { documentPosition : int
  , physicalPosition : int
  , inducedPosition : ordinal
  }

fun firstVisiblePhysicalRow
      window
      (rows : censoredKeyRow list)
      ({documentPosition, physicalPosition, inducedPosition} : censoredKeyRow) =
  let
    val threshold = inducedPosition - window + 1
    fun select [] selected = selected
      | select ((row : censoredKeyRow) :: remaining) selected =
          case #documentPosition row = documentPosition
               andalso #inducedPosition row >= threshold
               andalso #inducedPosition row <= inducedPosition of
              true => select remaining (Int.min (selected, #physicalPosition row))
            | false => select remaining selected
  in
    select rows physicalPosition
  end

fun lastVisiblePhysicalRow
      window
      (rows : censoredKeyRow list)
      ({documentPosition, physicalPosition, inducedPosition} : censoredKeyRow) =
  let
    val threshold = inducedPosition + window - 1
    fun select [] selected = selected
      | select ((row : censoredKeyRow) :: remaining) selected =
          case #documentPosition row = documentPosition
               andalso #inducedPosition row >= inducedPosition
               andalso #inducedPosition row <= threshold of
              true => select remaining (Int.max (selected, #physicalPosition row))
            | false => select remaining selected
  in
    select rows physicalPosition
  end

fun estimatePresentEdges
      estimator
      candidateQueries =
  estimator candidateQueries

(** The predicted continuous field is independent of the sampled rate.  Every
 * packet document owns exactly one aligned slot.  A false slot contributes no
 * candidate target; expanding true slots over their owned candidates produces
 * the filtered observation relation below. *)
type epsilonZTCDocumentRateSlot =
  { observed : bool
  , sampledLogEpsilon : scalar
  }

type epsilonZTCRateObservation =
  { candidateFieldPosition : int
  , sampledLogEpsilon : scalar
  , realizedPresent : bool
  }

fun epsilonZTCObservationLogit
      ({logCriticalEpsilon, positiveTransitionPrecision, ...} : edgeField)
      ({candidateFieldPosition, sampledLogEpsilon, ...}
        : epsilonZTCRateObservation) =
  Vector.sub (positiveTransitionPrecision, candidateFieldPosition)
  * (Vector.sub (logCriticalEpsilon, candidateFieldPosition)
     - sampledLogEpsilon)

type occupiedDescendantInterval =
  { refinementStage : int
  , first : int
  , limit : int
  }

(** One result of the only coefficient selection reduction. Implementations
 * begin with the unavoidable mandatory/root ancestor closure, then consume
 * the weighted-without-replacement complete-row proposal order once. A row is
 * admitted only when all newly required node and ancestor coefficient-row
 * costs fit under coefficientRowBudget. The first proposal group whose full
 * closure cost would cross the budget ends the accepted prefix; later rows are
 * not considered as a knapsack fill. Every node is charged by every row it
 * owns. The mandatory/root closure remains the unavoidable floor. There is no
 * independent Bernoulli mask and no post-hoc density trim.
 * selectedCoefficientRowPositions are finally gathered in their unchanged
 * generalized-Morton causal order. rejectedDescendantIntervals are produced
 * in this same reduction. *)
type realizedCoefficientSelection =
  { selectedCoefficientRowPositions : int list
  , acceptedNodePositions : int list
  , rejectedPrefixPositions : int list
  , rejectedDescendantIntervals : occupiedDescendantInterval list
  }

fun conditioningCoefficientValueRequest
      ({selectedCoefficientRowPositions, ...} : realizedCoefficientSelection) =
  { completeCoefficientRowPositions =
      Vector.fromList selectedCoefficientRowPositions
  }

fun decoderTargetCoefficientValueRequest completeCoefficientRowPositions =
  { completeCoefficientRowPositions = completeCoefficientRowPositions }

type coefficientSelectionReduction =
  { graph : refinementGraph
  , completeCoefficientLayout : coefficientRowLayout vector
  , mandatoryNodePositions : int list
  , selection : coefficientSelectionInput
  , proposalOrder : int vector
  }
  -> realizedCoefficientSelection

fun rootNodePositions ({parentPositions, ...} : refinementGraph) =
  List.filter
    (fn position => Vector.sub (parentPositions, position) < 0)
    (List.tabulate (Vector.length parentPositions, fn position => position))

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
       fn localOrdinal =>
         let
           val row = firstRow + localOrdinal
         in
           { refinementStage = Vector.sub (descendantFrontierStages, row)
           , first = Vector.sub (descendantFrontierFirsts, row)
           , limit = Vector.sub (descendantFrontierLimits, row)
           }
         end)
  end

(** Value-free layout/topology and complete PDF construction precede
 * selection. These intervals suppress conditioning source read, transfer,
 * coefficient-value materialization, c_in, H projection/embedding,
 * selected-body sequence allocation, and encoder attention. Decoder or metric
 * target values may still be requested later by stable complete-row position.
 *)
fun rejectedDescendantIntervals graph rejectedPrefixPositions =
  List.concat
    (List.map
      (occupiedDescendantIntervals graph)
      rejectedPrefixPositions)

fun coefficientRowsOwnedByNodes completeCoefficientLayout nodePositions =
  List.filter
    (fn rowPosition =>
      containsInt
        (#graphNodePosition
          (Vector.sub (completeCoefficientLayout, rowPosition)))
        nodePositions)
    (List.tabulate
      ( Vector.length completeCoefficientLayout
      , fn rowPosition => rowPosition
      ))

fun rejectedFrontierNodePositions
      ({parentPositions, ...} : refinementGraph)
      acceptedNodePositions =
  List.filter
    (fn nodePosition =>
      let
        val parentPosition = Vector.sub (parentPositions, nodePosition)
      in
        not (containsInt nodePosition acceptedNodePositions)
        andalso parentPosition >= 0
        andalso containsInt parentPosition acceptedNodePositions
      end)
    (List.tabulate
      (Vector.length parentPositions, fn nodePosition => nodePosition))

(** Concrete realization over the weighted-without-replacement proposal order.
 * The order is supplied by completeCoefficientPDFProposalOrder from the two
 * execution tensors (completeCoefficientPDF, replayUniforms). This fold stops
 * at its first unaffordable proposal; it never skips ahead. *)
fun realizeCoefficientSelectionFromProposalOrder
      ({ graph
       , completeCoefficientLayout
       , mandatoryNodePositions
       , selection = {coefficientRowBudget, ...}
       , proposalOrder
       } : { graph : refinementGraph
           , completeCoefficientLayout : coefficientRowLayout vector
           , mandatoryNodePositions : int list
           , selection : coefficientSelectionInput
           , proposalOrder : int vector
           }) =
  let
    val floorNodes =
      ancestorClosure
        graph
        (rootNodePositions graph @ mandatoryNodePositions)
    val floorCost =
      List.length
        (coefficientRowsOwnedByNodes completeCoefficientLayout floorNodes)
    val effectiveBudget = Int.max (coefficientRowBudget, floorCost)
    fun consume (proposalPosition, acceptedNodes) =
      case Int.compare (proposalPosition, Vector.length proposalOrder) of
          LESS =>
            let
              val rowPosition = Vector.sub (proposalOrder, proposalPosition)
              val proposedNode =
                #graphNodePosition
                  (Vector.sub (completeCoefficientLayout, rowPosition))
              val candidateNodes =
                ancestorClosure graph (proposedNode :: acceptedNodes)
              val candidateCost =
                List.length
                  (coefficientRowsOwnedByNodes
                    completeCoefficientLayout
                    candidateNodes)
            in
              case candidateCost <= effectiveBudget of
                  true => consume (proposalPosition + 1, candidateNodes)
                | false => acceptedNodes
            end
        | _ => acceptedNodes
    val acceptedNodes = consume (0, floorNodes)
    val selectedRows =
      coefficientRowsOwnedByNodes completeCoefficientLayout acceptedNodes
    val rejectedPrefixes =
      rejectedFrontierNodePositions graph acceptedNodes
  in
    { selectedCoefficientRowPositions = selectedRows
    , acceptedNodePositions = acceptedNodes
    , rejectedPrefixPositions = rejectedPrefixes
    , rejectedDescendantIntervals =
        rejectedDescendantIntervals graph rejectedPrefixes
    }
  end

(** Intrinsic and realized graph fields are already in the temporal-key,
 * stage-major, root, generalized-Morton order established above. Their rows
 * are restricted to edges whose parents are accepted, including negative
 * immediate-frontier labels; rejected descendant intervals are omitted before
 * RVQ. Complete-source critical targets remain source-side authority. Their RVQ
 * consumes that ordinary float row sequence.  Paths, root ordinals, stages,
 * schedule records, and CSR positions never become neural byte features or a
 * separately materialized Morton object. *)
type packedGraphField =
  { values : scalar vector vector
  , documentOffsets : int vector
  }

(** The candidate relation is constructed once from accepted parents. Both
 * metadata fields use these same edge positions and document offsets. *)
fun graphFieldOnFrontier
      ({values, ...} : packedGraphField)
      (edgePositions : int vector)
      (documentOffsets : int vector) : packedGraphField =
  { values = Vector.map (fn edge => Vector.sub (values, edge)) edgePositions
  , documentOffsets = documentOffsets
  }

type graphFieldRVQConfig =
  { fieldWidth : int
  , blockWidth : int
  , stageCount : int
  , codebookSize : int
  }

(** codebooks has shape stageCount x codebookSize x blockWidth x fieldWidth. *)
type graphFieldRVQParameters =
  { config : graphFieldRVQConfig
  , baseField : scalar vector
  , codebooks : scalar vector vector vector vector
  }

type graphFieldBlock =
  { values : scalar vector vector
  , validCount : int
  }

type packedGraphFieldBlocks =
  { blocks : graphFieldBlock vector
  , documentBlockOffsets : int vector
  }

type graphFieldRVQCode =
  { tokenIds : int vector
  , documentTokenOffsets : int vector
  }

type graphFieldRVQEncoding =
  { code : graphFieldRVQCode
  , reconstructedValues : scalar vector vector
  }

fun ceilingDiv numerator denominator =
  (numerator + denominator - 1) div denominator

fun exclusiveOffsets counts =
  let
    fun build (position, total, reversedOffsets) =
      case Int.compare (position, Vector.length counts) of
          LESS =>
            let
              val next = total + Vector.sub (counts, position)
            in
              build (position + 1, next, next :: reversedOffsets)
            end
        | _ => Vector.fromList (List.rev reversedOffsets)
  in
    build (0, 0, [0])
  end

fun owningInterval offsets position =
  let
    fun locate owner =
      case Int.compare (position, Vector.sub (offsets, owner + 1)) of
          LESS => owner
        | _ => locate (owner + 1)
  in
    locate 0
  end

fun graphFieldBlocks
      ({fieldWidth, blockWidth, ...} : graphFieldRVQConfig)
      ({values, documentOffsets} : packedGraphField) =
  let
    val documentCount = Vector.length documentOffsets - 1
    val documentBlockCounts =
      Vector.tabulate
        (documentCount,
         fn document =>
           ceilingDiv
             ( Vector.sub (documentOffsets, document + 1)
               - Vector.sub (documentOffsets, document)
             )
             blockWidth)
    val documentBlockOffsets = exclusiveOffsets documentBlockCounts
    val blockCount =
      Vector.sub (documentBlockOffsets, Vector.length documentBlockOffsets - 1)
    val zeroRow = Vector.tabulate (fieldWidth, fn _ => 0.0)
    fun makeBlock blockPosition =
      let
        val document = owningInterval documentBlockOffsets blockPosition
        val localBlock =
          blockPosition - Vector.sub (documentBlockOffsets, document)
        val documentFirst = Vector.sub (documentOffsets, document)
        val documentLimit = Vector.sub (documentOffsets, document + 1)
        val rowFirst = documentFirst + localBlock * blockWidth
        val validCount = Int.min (blockWidth, documentLimit - rowFirst)
        val blockValues =
          Vector.tabulate
            (blockWidth,
             fn ordinal =>
               case Int.compare (ordinal, validCount) of
                   LESS => Vector.sub (values, rowFirst + ordinal)
                 | _ => zeroRow)
      in
        { values = blockValues, validCount = validCount }
      end
  in
    { blocks = Vector.tabulate (blockCount, makeBlock)
    , documentBlockOffsets = documentBlockOffsets
    }
  end

fun addRows (left, right) =
  Vector.tabulate
    (Vector.length left,
     fn position => Vector.sub (left, position) + Vector.sub (right, position))

fun subtractRows (left, right) =
  Vector.tabulate
    (Vector.length left,
     fn position => Vector.sub (left, position) - Vector.sub (right, position))

fun addFieldBlocks (left, right) =
  Vector.tabulate
    (Vector.length left,
     fn position => addRows (Vector.sub (left, position),
                             Vector.sub (right, position)))

fun subtractFieldBlocks (left, right) =
  Vector.tabulate
    (Vector.length left,
     fn position => subtractRows (Vector.sub (left, position),
                                  Vector.sub (right, position)))

fun liveSquaredError fieldWidth validCount residual candidate =
  let
    fun rowError row =
      List.foldl
        op+
        0.0
        (List.tabulate
          (fieldWidth,
           fn lane =>
             let
               val difference =
                 Vector.sub (Vector.sub (residual, row), lane)
                 - Vector.sub (Vector.sub (candidate, row), lane)
             in
               difference * difference
             end))
    val numerator =
      List.foldl op+ 0.0 (List.tabulate (validCount, rowError))
    val denominator = Real.fromInt (Int.max (1, validCount * fieldWidth))
  in
    numerator / denominator
  end

fun chooseCodeword fieldWidth validCount residual codewords =
  let
    val firstError =
      liveSquaredError
        fieldWidth validCount residual (Vector.sub (codewords, 0))
    fun choose (position, selected, selectedError) =
      case Int.compare (position, Vector.length codewords) of
          LESS =>
            let
              val candidateError =
                liveSquaredError
                  fieldWidth
                  validCount
                  residual
                  (Vector.sub (codewords, position))
            in
              case Real.compare (candidateError, selectedError) of
                  LESS => choose (position + 1, position, candidateError)
                | _ => choose (position + 1, selected, selectedError)
            end
        | _ => selected
  in
    choose (1, 0, firstError)
  end

type graphFieldBlockEncoding =
  { tokenIds : int vector
  , reconstructed : scalar vector vector
  }

fun quantizeGraphFieldBlock
      ({ config = {fieldWidth, blockWidth, stageCount, codebookSize}
       , baseField
       , codebooks
       } : graphFieldRVQParameters)
      ({values, validCount} : graphFieldBlock) =
  let
    val initial = Vector.tabulate (blockWidth, fn _ => baseField)
    fun quantize (stage, reconstructed, reversedTokens) =
      case Int.compare (stage, stageCount) of
          LESS =>
            let
              val residual = subtractFieldBlocks (values, reconstructed)
              val stageCodebook = Vector.sub (codebooks, stage)
              val selected =
                chooseCodeword
                  fieldWidth validCount residual stageCodebook
              val next =
                addFieldBlocks
                  (reconstructed, Vector.sub (stageCodebook, selected))
              val token = stage * codebookSize + selected
            in
              quantize (stage + 1, next, token :: reversedTokens)
            end
        | _ =>
            { tokenIds = Vector.fromList (List.rev reversedTokens)
            , reconstructed = reconstructed
            }
  in
    quantize (0, initial, [])
  end

fun encodeGraphField
      (parameters as
        {config = {blockWidth, stageCount, ...}, ...}
        : graphFieldRVQParameters)
      (field as {values, documentOffsets} : packedGraphField) =
  let
    val {blocks, documentBlockOffsets} =
      graphFieldBlocks (#config parameters) field
    val encodedBlocks =
      Vector.map (quantizeGraphFieldBlock parameters) blocks
    val tokenIds =
      Vector.concat
        (List.tabulate
          (Vector.length encodedBlocks,
           fn block => #tokenIds (Vector.sub (encodedBlocks, block))))
    val documentTokenOffsets =
      Vector.map (fn offset => offset * stageCount) documentBlockOffsets
    fun reconstructRow row =
      let
        val document = owningInterval documentOffsets row
        val localRow = row - Vector.sub (documentOffsets, document)
        val block =
          Vector.sub (documentBlockOffsets, document)
          + localRow div blockWidth
        val ordinal = localRow mod blockWidth
      in
        Vector.sub (#reconstructed (Vector.sub (encodedBlocks, block)), ordinal)
      end
  in
    { code =
        { tokenIds = tokenIds
        , documentTokenOffsets = documentTokenOffsets
        }
    , reconstructedValues =
        Vector.tabulate (Vector.length values, reconstructRow)
    }
  end

fun decodeGraphFieldDocument
      ({ config = {blockWidth, stageCount, codebookSize, ...}
       , baseField
       , codebooks
       } : graphFieldRVQParameters)
      ({tokenIds, documentTokenOffsets} : graphFieldRVQCode)
      document
      documentRowCount =
  let
    val tokenFirst = Vector.sub (documentTokenOffsets, document)
    fun decodeBlock localBlock =
      let
        val initial = Vector.tabulate (blockWidth, fn _ => baseField)
        fun decodeStage (stage, reconstructed) =
          case Int.compare (stage, stageCount) of
              LESS =>
                let
                  val token =
                    Vector.sub
                      (tokenIds, tokenFirst + localBlock * stageCount + stage)
                  val localIdentifier = token - stage * codebookSize
                  val atom =
                    Vector.sub (Vector.sub (codebooks, stage), localIdentifier)
                in
                  decodeStage
                    (stage + 1, addFieldBlocks (reconstructed, atom))
                end
            | _ => reconstructed
      in
        decodeStage (0, initial)
      end
    val blockCount = ceilingDiv documentRowCount blockWidth
    val blocks = Vector.tabulate (blockCount, decodeBlock)
  in
    Vector.tabulate
      (documentRowCount,
       fn row =>
         Vector.sub
           (Vector.sub (blocks, row div blockWidth), row mod blockWidth))
  end

(** Local identifiers are stage * codebookSize + selectedCodeword.  Intrinsic
 * and realized streams receive disjoint outer offsets after the exact geometry
 * vocabulary before their identifiers enter the one shared literal metadata
 * embedding.  Decoding removes those known namespaces; it never interprets an
 * identifier as a graph coordinate. *)
fun namespaceGraphFieldTokens namespace tokenIds =
  Vector.map (fn token => namespace + token) tokenIds

type metadata =
  { metadataImageTokens : int list
  , intrinsicSparsityTokens : int list
  , realizedGraphTokens : int list
  }

type rootedCoefficient =
  { temporalPrecedenceKey : temporalPrecedenceKey
  , sourceRootOrdinal : ordinal
  , completeRowPosition : int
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
       , completeRowPosition = _
       , coefficient =
           ({ refinementStage = leftStage
            , mortonPath = leftPath
            , address = leftAddress
            , ...
            }, _)
       } : rootedCoefficient,
       { temporalPrecedenceKey = rightKey
       , sourceRootOrdinal = rightOrdinal
       , completeRowPosition = _
       , coefficient =
           ({ refinementStage = rightStage
            , mortonPath = rightPath
            , address = rightAddress
            , ...
            }, _)
       } : rootedCoefficient) =
  case compareOrdinalLists (leftKey, rightKey) of
      EQUAL =>
        (case Int.compare (leftStage, rightStage) of
            EQUAL =>
              (case IntInf.compare (leftOrdinal, rightOrdinal) of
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
                | order => order)
          | order => order)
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

fun prefix count input =
  Vector.tabulate (count, fn index => Vector.sub (input, index))

type coefficientAffinePair =
  { embedding : affine
  , unembedding : affine
  }

type coefficientAffines =
  { hiddenDim : int
  , coefficientsPerPatch : int
  , coarsest : coefficientAffinePair
  , refined : coefficientAffinePair
  }

fun coefficientAffinePairForFamily
      ({coarsest, refined, ...} : coefficientAffines)
      projectionFamily =
  case projectionFamily of
      CoarsestProjection => coarsest
    | RefinedProjection => refined

fun applyCoefficientCIn populationSigmas (coefficient : coefficient) =
  let
    val sigma = coefficientPopulationSigmaForRow populationSigmas coefficient
  in
    Vector.map (fn value => value / sigma) (coefficientValues coefficient)
  end

fun applyCoefficientCOut populationSigmas coefficient normalizedValues =
  let
    val sigma = coefficientPopulationSigmaForRow populationSigmas coefficient
  in
    Vector.map (fn value => sigma * value) normalizedValues
  end

(** User correction, 2026-09-14: eight coefficient locations per patch by
 * default, not one coefficient per projection. Complete Morton ordinals and
 * patch slots survive selection. Channels remain cell-major value lanes. *)
fun coefficientPatches ({coefficientsPerPatch = k, ...} : coefficientAffines)
      (rows : rootedCoefficient list) =
  let
    fun key ({completeRowPosition, sourceRootOrdinal, temporalPrecedenceKey, coefficient, ...} : rootedCoefficient) =
      (completeRowPosition div k, sourceRootOrdinal, temporalPrecedenceKey,
       #refinementStage (coefficientLayout coefficient),
       coefficientProjectionFamilyForStage
         (#refinementStage (coefficientLayout coefficient)))
    fun build ([], current, reversed) =
          List.rev (if List.null current then reversed else List.rev current :: reversed)
      | build (row :: rest, [], reversed) = build (rest, [row], reversed)
      | build (row :: rest, current as first :: _, reversed) =
          if key row = key first then build (rest, row :: current, reversed)
          else build (rest, [row], List.rev current :: reversed)
  in build (rows, [], []) end

fun denseRectangle count ({weight, bias} : affine) input =
  Vector.tabulate (count, fn row =>
    Vector.sub (bias, row) + dot
      (prefix (Vector.length input) (Vector.sub (weight, row)), input))

fun patchAffinePair affines (patch : rootedCoefficient list) =
  coefficientAffinePairForFamily affines
    (coefficientProjectionFamilyForStage
      (#refinementStage (coefficientLayout (#coefficient (hd patch)))))

fun normalizedPatchValues
      ({coefficientsPerPatch = k, ...} : coefficientAffines)
      populationSigmas (patch : rootedCoefficient list) =
  let
    val channels = #validCount (coefficientLayout (#coefficient (hd patch)))
    fun value scalarPosition =
      case List.find
        (fn ({completeRowPosition, ...} : rootedCoefficient) =>
          completeRowPosition mod k = scalarPosition div channels) patch of
          NONE => 0.0
        | SOME {coefficient, ...} =>
            Vector.sub (applyCoefficientCIn populationSigmas coefficient,
                        scalarPosition mod channels)
  in Vector.tabulate (k * channels, value) end

fun embedCoefficientPatch (affines as {hiddenDim, ...} : coefficientAffines)
      populationSigmas patch =
  denseRectangle hiddenDim (#embedding (patchAffinePair affines patch))
    (normalizedPatchValues affines populationSigmas patch)

fun rootedCoefficientWithValues
      ({temporalPrecedenceKey, sourceRootOrdinal, completeRowPosition, coefficient}
       : rootedCoefficient) values =
  { temporalPrecedenceKey = temporalPrecedenceKey
  , sourceRootOrdinal = sourceRootOrdinal
  , completeRowPosition = completeRowPosition
  , coefficient = (coefficientLayout coefficient, values)
  }

fun unembedNormalizedCoefficientPatch
      (affines as {coefficientsPerPatch = k, ...} : coefficientAffines)
      (patch : rootedCoefficient list) hidden =
  let
    val channels = #validCount (coefficientLayout (#coefficient (hd patch)))
    val values = denseRectangle (k * channels)
      (#unembedding (patchAffinePair affines patch)) hidden
  in List.map
    (fn row as {completeRowPosition, ...} : rootedCoefficient =>
      rootedCoefficientWithValues row
        (Vector.tabulate (channels, fn lane =>
          Vector.sub (values, (completeRowPosition mod k) * channels + lane))))
    patch
  end

fun restoreCoefficient populationSigmas (coefficient : coefficient) =
  ( coefficientLayout coefficient
  , applyCoefficientCOut populationSigmas coefficient (coefficientValues coefficient)
  )

fun autoembedCoefficientPatch affines populationSigmas patch =
  List.map
    (fn row as {coefficient, ...} : rootedCoefficient =>
      rootedCoefficientWithValues row
        (applyCoefficientCOut populationSigmas coefficient (coefficientValues coefficient)))
    (unembedNormalizedCoefficientPatch affines patch
      (embedCoefficientPatch affines populationSigmas patch))

fun headerRVQTokens
      ({ metadataImageTokens
       , intrinsicSparsityTokens
       , realizedGraphTokens
       } : metadata) =
  metadataImageTokens @ intrinsicSparsityTokens @ realizedGraphTokens

(** Header tokens are transmitted autoencoder code.  Source-selected
 * synthesis consumes metadata recovered from those tokens; it may not close
 * over the pre-tokenization source descriptor.  Coefficient layout remains
 * the explicit task-coordinate relation and is supplied separately. *)
type loweredDocument =
  { headerRVQTokens : int list
  , bodyCoefficientEmbeddings : hidden list
  }

type transmittedDocumentCode =
  { headerRVQTokens : int list
  , bodyLatents : hidden list
  }

fun takePrefix count values =
  if count <= 0 then []
  else
    case values of
        [] => []
      | value :: rest => value :: takePrefix (count - 1) rest

fun headerRVQTokensAtRate
      intrinsicCount
      realizedCount
      ({ metadataImageTokens
       , intrinsicSparsityTokens
       , realizedGraphTokens
       } : metadata) =
  metadataImageTokens
  @ takePrefix intrinsicCount intrinsicSparsityTokens
  @ takePrefix realizedCount realizedGraphTokens

fun bodyCoefficientEmbeddings affines populationSigmas rootedCoefficients =
  List.map (embedCoefficientPatch affines populationSigmas)
    (coefficientPatches affines rootedCoefficients)

(** The header occurs once.  A temporal key names one availability class;
 * equal-key roots share the stage-major frontier.  Consequently stage is
 * compared before stable root ordinal, and every stage under an earlier key
 * remains before the first stage under a later key. *)
fun lowerDocument
      affines
      populationSigmas
      ({schedule, ...} : geometry)
      ({metadata, coefficients, ...} : basisDocument) =
  { headerRVQTokens = headerRVQTokens metadata
  , bodyCoefficientEmbeddings =
      bodyCoefficientEmbeddings
        affines
        populationSigmas
        (stableSortBy (compareRootedCoefficients schedule) coefficients)
  }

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

fun autoencodeDocument
      affines
      populationSigmas
      encode
      decodeMetadataImage
      decodeCoefficientRows
      synthesis
      completeCoefficientLayout
      geometry
      document =
  let
    val transmitted : transmittedDocumentCode =
      encode (lowerDocument affines populationSigmas geometry document)
    val decodedMetadataImage : decodedMetadataImage =
      decodeMetadataImage (#headerRVQTokens transmitted)
    val decodedCoefficientRows : rootedCoefficient list =
      decodeCoefficientRows
        completeCoefficientLayout
        (#bodyLatents transmitted)
    val synthesized =
      synthesis (decodedMetadataImage, decodedCoefficientRows)
  in
    { decodedMetadataImage = decodedMetadataImage
    , decodedCoefficientRows = decodedCoefficientRows
    , synthesized = synthesized
    }
  end

fun autoembedDocument
      affines
      populationSigmas
      ({metadata, graph, coefficients} : basisDocument) =
  { metadata = metadata
  , graph = graph
  , coefficients = List.concat
      (List.map (autoembedCoefficientPatch affines populationSigmas)
        (coefficientPatches affines coefficients))
  }

(** Autoembedding evidence is coefficient-native.  The exact same reduction
 * is mapped over every configured source document; no synthesis functional or
 * source case participates.  An empty selected relation has no error value and
 * cannot be represented as a successful zero-error observation.  Production
 * retains one fixed-bound density of each normalized input scalar against its
 * normalized output scalar.  Projection-family evidence uses the same total
 * refinement-stage reduction as production embedding and unembedding, while
 * population evidence uses the independent statistical-class/resolution-band
 * foreign key. *)

type normalizedCoefficientPair =
  { family : coefficientProjectionFamily
  , statisticalClass : int
  , resolutionBand : int
  , populationSigma : scalar
  , rawTarget : scalar
  , rawOutput : scalar
  , target : scalar
  , output : scalar
  }

type autoembeddingProjectionEvidence =
  { family : coefficientProjectionFamily
  , selectedCoefficientRows : int
  , selectedCoefficientScalars : int
  , densityOutOfBoundScalars : int
  , nonfiniteScalars : int
  , rawCoefficientMSEAfterCOut : scalar option
  , normalizedCoefficientMSEBeforeCOut : scalar option
  }

type autoembeddingPopulationEvidence =
  { statisticalClass : int
  , resolutionBand : int
  , populationSigma : scalar
  , selectedCoefficientRows : int
  , selectedCoefficientScalars : int
  , densityOutOfBoundScalars : int
  , nonfiniteScalars : int
  , rawCoefficientMSEAfterCOut : scalar option
  , normalizedCoefficientMSEBeforeCOut : scalar option
  }

type autoembeddingEvidence =
  { selectedCoefficientRows : int
  , selectedCoefficientScalars : int
  , targetCoefficientRMSAfterCOut : scalar option
  , autoembeddedCoefficientRMSAfterCOut : scalar option
  , rawCoefficientMSEAfterCOut : scalar option
  , normalizedCoefficientMSEBeforeCOut : scalar option
  , projectionEvidence : autoembeddingProjectionEvidence list
  , populationEvidence : autoembeddingPopulationEvidence list
  , densityName : string
  , densityMinimum : scalar
  , densityMaximum : scalar
  , densityBinCount : int
  , densityCounts : int list list list
  }

val autoembeddingDensityName = "normalized_coefficient_transport_density_v1"
val autoembeddingDensityMinimum = ~8.0
val autoembeddingDensityMaximum = 8.0
val autoembeddingDensityBinCount = 64

fun selectedScalarCount coefficients =
  List.foldl
    (fn (({validCount, ...}, _) : coefficient, count) => count + validCount)
    0
    coefficients

fun selectedSquaredEnergy coefficients =
  List.foldl
    (fn (coefficient, energy) => coefficientRowSquaredL2 coefficient + energy)
    0.0
    coefficients

fun selectedScalarsAreFinite coefficients =
  List.all
    (fn (({validCount, ...}, values) : coefficient) =>
      List.all
        Real.isFinite
        (List.tabulate
          (validCount, fn lane => Vector.sub (values, lane))))
    coefficients

fun pairedSquaredError (targets, outputs) =
  List.foldl
    (fn ((target : coefficient, output : coefficient), energy) =>
      let
        val {validCount = live, ...} = coefficientLayout target
        val targetValues = coefficientValues target
        val outputValues = coefficientValues output
        val rowError =
          List.foldl
            op+
            0.0
            (List.tabulate
              (live,
               fn lane =>
                 let
                   val difference =
                     Vector.sub (targetValues, lane)
                     - Vector.sub (outputValues, lane)
                 in
                   difference * difference
                 end))
      in
        energy + rowError
      end)
    0.0
    (ListPair.zipEq (targets, outputs))

(** This is the coefficient value objective: the decoder rows here are the
 * normalized rows emitted before c_out.  Raw task metrics and synthesis use
 * restoreCoefficient first and therefore operate after c_out. *)
fun normalizedCoefficientSquaredErrorBeforeCOut
      populationSigmas
      (targets, normalizedOutputs) =
  List.foldl
    (fn ((target : coefficient, normalizedOutput : coefficient), energy) =>
      let
        val sigma = coefficientPopulationSigmaForRow populationSigmas target
        val {validCount, ...} = coefficientLayout target
        val targetValues = coefficientValues target
        val normalizedOutputValues = coefficientValues normalizedOutput
        val rowError =
          List.foldl
            op+
            0.0
            (List.tabulate
              (validCount,
               fn lane =>
                 let
                   val difference =
                     Vector.sub (targetValues, lane) / sigma
                     - Vector.sub (normalizedOutputValues, lane)
                 in
                   difference * difference
                 end))
      in
        energy + rowError
      end)
    0.0
    (ListPair.zipEq (targets, normalizedOutputs))

fun normalizedCoefficientPairs populationSigmas (targets, outputs) =
  List.concat
    (ListPair.mapEq
      (fn (target : coefficient, output : coefficient) =>
        let
          val sigma = coefficientPopulationSigmaForRow populationSigmas target
          val { validCount
              , refinementStage
              , statisticalClass
              , resolutionBand
              , ...
              } = coefficientLayout target
          val targetValues = coefficientValues target
          val outputValues = coefficientValues output
        in
          List.tabulate
            (validCount,
             fn lane =>
               { family =
                   coefficientProjectionFamilyForStage
                     refinementStage
               , statisticalClass = statisticalClass
               , resolutionBand = resolutionBand
               , populationSigma = sigma
               , rawTarget = Vector.sub (targetValues, lane)
               , rawOutput = Vector.sub (outputValues, lane)
               , target = Vector.sub (targetValues, lane) / sigma
               , output = Vector.sub (outputValues, lane) / sigma
               })
        end)
      (targets, outputs))

fun pairIsFinite ({target, output, ...} : normalizedCoefficientPair) =
  Real.isFinite target andalso Real.isFinite output

fun pairIsInDensityBounds (pair : normalizedCoefficientPair) =
  pairIsFinite pair
  andalso #target pair >= autoembeddingDensityMinimum
  andalso #target pair < autoembeddingDensityMaximum
  andalso #output pair >= autoembeddingDensityMinimum
  andalso #output pair < autoembeddingDensityMaximum

fun densityBin value =
  Real.floor
    ((value - autoembeddingDensityMinimum)
     * Real.fromInt autoembeddingDensityBinCount
     / (autoembeddingDensityMaximum - autoembeddingDensityMinimum))

fun projectionFamilyOrdinal CoarsestProjection = 0
  | projectionFamilyOrdinal RefinedProjection = 1

fun autoembeddingProjectionEvidence family targets pairs =
  let
    val rows =
      List.filter
        (fn (coefficient : coefficient) =>
          coefficientProjectionFamilyForStage
            (#refinementStage (coefficientLayout coefficient)) = family)
        targets
    val selectedPairs =
      List.filter
        (fn ({family = pairFamily, ...} : normalizedCoefficientPair) =>
          pairFamily = family)
        pairs
    val finitePairs = List.filter pairIsFinite selectedPairs
    val inBoundPairs = List.filter pairIsInDensityBounds selectedPairs
    val scalars = List.length selectedPairs
    val finite = List.length finitePairs
    val squareError =
      List.foldl
        (fn ({target, output, ...} : normalizedCoefficientPair, sum) =>
          let
            val difference = target - output
          in
            sum + difference * difference
          end)
        0.0
        finitePairs
    val rawSquareError =
      List.foldl
        (fn ({rawTarget, rawOutput, ...} : normalizedCoefficientPair, sum) =>
          let
            val difference = rawTarget - rawOutput
          in
            sum + difference * difference
          end)
        0.0
        finitePairs
  in
    { family = family
    , selectedCoefficientRows = List.length rows
    , selectedCoefficientScalars = scalars
    , densityOutOfBoundScalars = finite - List.length inBoundPairs
    , nonfiniteScalars = scalars - finite
    , rawCoefficientMSEAfterCOut =
        case (scalars, finite = scalars) of
            (0, _) => NONE
          | (_, true) => SOME (rawSquareError / Real.fromInt scalars)
          | (_, false) => NONE
    , normalizedCoefficientMSEBeforeCOut =
        case (scalars, finite = scalars) of
            (0, _) => NONE
          | (_, true) => SOME (squareError / Real.fromInt scalars)
          | (_, false) => NONE
    }
  end

fun coefficientHasPopulationCoordinate
      ({statisticalClass, resolutionBand, ...} : coefficientPopulationSigma)
      (coefficient : coefficient) =
  #statisticalClass (coefficientLayout coefficient) = statisticalClass
  andalso #resolutionBand (coefficientLayout coefficient) = resolutionBand

fun pairHasPopulationCoordinate
      ({statisticalClass, resolutionBand, ...} : coefficientPopulationSigma)
      (pair : normalizedCoefficientPair) =
  #statisticalClass pair = statisticalClass
  andalso #resolutionBand pair = resolutionBand

fun autoembeddingPopulationEvidence population targets pairs =
  let
    val selectedRows =
      List.filter (coefficientHasPopulationCoordinate population) targets
    val selectedPairs =
      List.filter (pairHasPopulationCoordinate population) pairs
    val finitePairs = List.filter pairIsFinite selectedPairs
    val inBoundPairs = List.filter pairIsInDensityBounds selectedPairs
    val scalars = List.length selectedPairs
    val finite = List.length finitePairs
    val normalizedSquareError =
      List.foldl
        (fn ({target, output, ...} : normalizedCoefficientPair, sum) =>
          let
            val difference = target - output
          in
            sum + difference * difference
          end)
        0.0
        finitePairs
    val rawSquareError =
      List.foldl
        (fn ({rawTarget, rawOutput, ...} : normalizedCoefficientPair, sum) =>
          let
            val difference = rawTarget - rawOutput
          in
            sum + difference * difference
          end)
        0.0
        finitePairs
  in
    { statisticalClass = #statisticalClass population
    , resolutionBand = #resolutionBand population
    , populationSigma = #sigma population
    , selectedCoefficientRows = List.length selectedRows
    , selectedCoefficientScalars = scalars
    , densityOutOfBoundScalars = finite - List.length inBoundPairs
    , nonfiniteScalars = scalars - finite
    , rawCoefficientMSEAfterCOut =
        case (scalars, finite = scalars) of
            (0, _) => NONE
          | (_, true) => SOME (rawSquareError / Real.fromInt scalars)
          | (_, false) => NONE
    , normalizedCoefficientMSEBeforeCOut =
        case (scalars, finite = scalars) of
            (0, _) => NONE
          | (_, true) => SOME (normalizedSquareError / Real.fromInt scalars)
          | (_, false) => NONE
    }
  end

fun autoembeddingDensityCounts pairs =
  let
    val bins = autoembeddingDensityBinCount
    val counts = Array.array (2 * bins * bins, 0)
    fun accumulate (pair : normalizedCoefficientPair) =
      case pairIsInDensityBounds pair of
          false => ()
        | true =>
            let
              val position =
                projectionFamilyOrdinal (#family pair) * bins * bins
                + densityBin (#target pair) * bins
                + densityBin (#output pair)
            in
              Array.update (counts, position, Array.sub (counts, position) + 1)
            end
    val _ = List.app accumulate pairs
  in
    List.tabulate
      (2,
       fn family =>
         List.tabulate
           (bins,
            fn targetBin =>
              List.tabulate
                (bins,
                 fn outputBin =>
                   Array.sub
                     ( counts
                     , family * bins * bins + targetBin * bins + outputBin))))
  end

fun autoembeddingEvidence affines populationSigmas document =
  let
    val {coefficients = rootedTargets, ...} : basisDocument = document
    val {coefficients = rootedOutputs, ...} : basisDocument =
      autoembedDocument affines populationSigmas document
    val targets =
      List.map
        (fn ({coefficient, ...} : rootedCoefficient) => coefficient)
        rootedTargets
    val outputs =
      List.map
        (fn ({coefficient, ...} : rootedCoefficient) => coefficient)
        rootedOutputs
    val pairs = normalizedCoefficientPairs populationSigmas (targets, outputs)
    val scalars = selectedScalarCount targets
    val finite = List.length (List.filter pairIsFinite pairs)
    val targetEnergy = selectedSquaredEnergy targets
    val outputEnergy = selectedSquaredEnergy outputs
    val error = pairedSquaredError (targets, outputs)
    val normalizedError =
      List.foldl
        (fn ({target, output, ...} : normalizedCoefficientPair, sum) =>
          let
            val difference = target - output
          in
            sum + difference * difference
          end)
        0.0
        pairs
    val denominator = Real.fromInt (Int.max (scalars, 1))
    val nonempty = scalars > 0
    val targetDefined = nonempty andalso selectedScalarsAreFinite targets
    val outputDefined = nonempty andalso selectedScalarsAreFinite outputs
    val pairDefined = nonempty andalso finite = scalars
  in
    { selectedCoefficientRows = List.length targets
    , selectedCoefficientScalars = scalars
    , targetCoefficientRMSAfterCOut =
        case targetDefined of
            true => SOME (Math.sqrt (targetEnergy / denominator))
          | false => NONE
    , autoembeddedCoefficientRMSAfterCOut =
        case outputDefined of
            true => SOME (Math.sqrt (outputEnergy / denominator))
          | false => NONE
    , rawCoefficientMSEAfterCOut =
        case pairDefined of
            true => SOME (error / denominator)
          | false => NONE
    , normalizedCoefficientMSEBeforeCOut =
        case pairDefined of
            true => SOME (normalizedError / denominator)
          | false => NONE
    , projectionEvidence =
        List.map
          (fn family =>
            autoembeddingProjectionEvidence family targets pairs)
          [CoarsestProjection, RefinedProjection]
    , populationEvidence =
        List.map
          (fn population =>
            autoembeddingPopulationEvidence population targets pairs)
          (List.filter
            (fn population =>
              List.exists
                (coefficientHasPopulationCoordinate population)
                targets)
            populationSigmas)
    , densityName = autoembeddingDensityName
    , densityMinimum = autoembeddingDensityMinimum
    , densityMaximum = autoembeddingDensityMaximum
    , densityBinCount = autoembeddingDensityBinCount
    , densityCounts = autoembeddingDensityCounts pairs
    }
  end

type policyOutput =
  { policyCoordinates : real vector
  , completeTarget : basisDocument
  , conditioning : basisDocument
  , reconstruction : basisDocument
  }

fun measureEveryOutput measure outputs =
  List.map
    (fn ({completeTarget, conditioning, reconstruction, ...} : policyOutput) =>
      measure
        { completeTarget = completeTarget
        , conditioning = conditioning
        , reconstruction = reconstruction
        })
    outputs

(** The complete target supplies primary support/value quality.  Conditioning
 * supplies only the policy/reconstruction decomposition.  It is neither an
 * output mask nor an alternate task target.  There is no distinguished public
 * output, refinement-depth-only evaluator, or unmeasured loss-bearing path in
 * this reduction. *)
