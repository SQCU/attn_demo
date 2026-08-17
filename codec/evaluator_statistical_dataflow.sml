(***
 * Statistical evaluator algebra.
 *
 * A measure sees one coordinate. It cannot see the dataset and therefore
 * cannot erase its document axis. Reduction is a separate terminal consumer
 * of the complete relation. Population measures derive additional columns
 * from that relation without replacing it.
 ***)

signature EVALUATOR_STATISTICAL_DATAFLOW =
sig
  type sampleKey
  type rate
  type control
  type metric
  type scalar
  type target
  type reconstruction
  type descriptor
  type summary

  type coordinate =
    { sampleKey : sampleKey
    , rate : rate
    , control : control
    }

  type pair =
    { coordinate : coordinate
    , target : target
    , reconstruction : reconstruction
    }

  type measurement = metric * scalar
  type relation
  type summaryRelation
  type evidence

  (* A leaf maps one pair to zero or more named scalar measurements. *)
  type measure = pair -> measurement vector

  (* A descriptor is retained per coordinate for population functionals. *)
  type describe = pair -> descriptor vector
  type populationMeasure = relation -> measurement vector

  (* Cartesian traversal belongs here, once, rather than inside each leaf. *)
  val tabulate :
       sampleKey vector
    -> rate vector
    -> control vector
    -> (coordinate -> pair)
    -> pair vector

  val lift : measure -> pair vector -> relation
  val liftMany : measure vector -> pair vector -> relation
  val retainDescriptors : describe vector -> pair vector -> relation
  val concatenate : relation vector -> relation

  (* Derivation appends population columns and preserves the source relation. *)
  val derive : populationMeasure vector -> relation -> relation

  (* These are the only operations which may reduce the document axis. *)
  val summarize : (scalar vector -> summary) -> relation -> summaryRelation
  val pairedDelta : relation -> relation -> relation

  (* Consumers share one relation; none recomputes a measurement. *)
  val selectEvidence : (coordinate -> bool) -> relation -> evidence
  val logRelation : relation -> unit
  val logSummaries : summaryRelation -> unit
end

functor EvaluatorProgramFn (E : EVALUATOR_STATISTICAL_DATAFLOW) =
struct
  fun evaluate
      sampleKeys
      rates
      controls
      pairAt
      measures
      descriptors
      populationMeasures
      reducer
      evidenceSelector =
    let
      val pairs = E.tabulate sampleKeys rates controls pairAt
      val scalarRelation = E.liftMany measures pairs
      val descriptorRelation = E.retainDescriptors descriptors pairs
      val completeRelation = E.derive populationMeasures
        (E.concatenate #[scalarRelation, descriptorRelation])
      val summaries = E.summarize reducer completeRelation
      val evidence = E.selectEvidence evidenceSelector completeRelation
    in
      (E.logRelation completeRelation;
       E.logSummaries summaries;
       {measurements = completeRelation,
        summaries = summaries,
        evidence = evidence})
    end
end

