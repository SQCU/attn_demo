(***
 * Algebra for text-defined sparse coefficient images.
 *
 * This is the specification.  In particular, QueryDepth is absent from
 * sampleDomain, sampleTextDiv, and typeset.  A scene is authored once; a
 * coefficient query only observes that scene at a requested dyadic depth.
 ***)

signature TEXT_SPARSE_SCENE =
sig
  type seed
  type text
  type scalar
  type point = scalar * scalar
  type rect = {left : scalar, top : scalar, width : scalar, height : scalar}
  type domain = {extent : rect, aspect : scalar}
  type padding = {left : scalar, top : scalar, right : scalar, bottom : scalar}
  type divPolicy
  type glyphMetrics
  type glyphScene
  type coefficientRows
  type ztcRows
  type queryDepth = int
  type epsilon

  datatype originPolicy = Pinned | UniformWithinDiv
  datatype wrappingPolicy = GreedyWords | GreedyGlyphs
  datatype contentPolicy =
      FitComplete
    | ClipPrefix                         (* explicit legacy ablation only *)
  datatype scalePolicy =
      ContinuousMaxFit
    | DiscreteUniform of scalar list
    | DiscreteFirstFit of scalar list   (* explicit legacy ablation only *)
  datatype coordinateBasis =
      SceneCoordinates
    | QueryGridCoordinates              (* explicit legacy ablation only *)

  type layoutPolicy =
    { padding : padding
    , origin : originPolicy
    , wrapping : wrappingPolicy
    , content : contentPolicy
    , scale : scalePolicy
    , coordinates : coordinateBasis
    , textDiv : divPolicy
    , lineSpacing : scalar
    }

  type layout =
    { domain : domain
    , textDiv : rect
    , contentDiv : rect
    , policy : layoutPolicy
    }

  type scene =
    { domain : domain
    , textDiv : rect
    , glyphs : glyphScene
    }

  val sampleDomain : seed -> domain
  val sampleTextDiv : layoutPolicy -> seed -> domain -> rect
  val inset : rect -> padding -> rect

  (***
   * The domain and text div precede text. FitComplete changes wrapping and a
   * continuous glyph transform so every character occupies that fixed div;
   * it never grows the domain or div around the record.
   ***)
  val typeset : glyphMetrics -> layout -> text -> glyphScene
  val authorScene : glyphMetrics -> layoutPolicy -> seed -> text -> scene

  (* Querying extends one immutable Morton tree; it never re-typesets. *)
  val querySparseHaar : queryDepth -> scene -> coefficientRows
  val epsilonZTC : epsilon -> coefficientRows -> ztcRows

  val renderAt : queryDepth -> epsilon -> scene -> ztcRows
end

functor TextSparseSceneFn (A : TEXT_SPARSE_SCENE) =
struct
  fun make metrics policy seed story =
    A.authorScene metrics policy seed story

  fun coefficients depth scene = A.querySparseHaar depth scene

  fun sparseImage depth epsilon scene =
    A.epsilonZTC epsilon (coefficients depth scene)

  (* Prefix consistency is structural: both calls query the same scene. *)
  fun lodPair shallow deep scene =
    (coefficients shallow scene, coefficients deep scene)
end

functor TextPolicyFn (A : TEXT_SPARSE_SCENE) =
struct
  (*** Production: complete content in scale-independent coordinates. ***)
  fun production padding textDiv lineSpacing : A.layoutPolicy =
    { padding = padding
    , origin = A.Pinned
    , wrapping = A.GreedyWords
    , content = A.FitComplete
    , scale = A.ContinuousMaxFit
    , coordinates = A.SceneCoordinates
    , textDiv = textDiv
    , lineSpacing = lineSpacing
    }

  (***
   * Exact behavioral class of the retired renderer.  The algebra is
   * unchanged; only operands differ. QueryGridCoordinates makes layout depend
   * on L, and ClipPrefix makes exhaustion look like successful publication.
   ***)
  fun legacyDepthCoupledPrefix padding textDiv lineSpacing candidateScales
      : A.layoutPolicy =
    { padding = padding
    , origin = A.Pinned
    , wrapping = A.GreedyWords
    , content = A.ClipPrefix
    , scale = A.DiscreteFirstFit candidateScales
    , coordinates = A.QueryGridCoordinates
    , textDiv = textDiv
    , lineSpacing = lineSpacing
    }
end
