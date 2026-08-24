(**
 * Executable specification for coefficient-basis integration.
 *
 * This file specifies composition by reduction over explicit operands.  It is
 * deliberately not an object model.  A production lowering may use different
 * storage types, but it must preserve these operations and their ordering.
 *)

type hidden = real vector
type address = int vector

type coefficient =
  { address : address
  , row : hidden
  }

type relation = (string * real vector) list

(** A basis is selected by the source/configuration before model execution.
 * Nothing inside the model infers this record from header values, modality
 * numbers, tensor widths, or coefficient statistics. *)
type basis_program =
  { name : string
  , task_relation : coefficient list * coefficient list -> relation
  , rate_relation : coefficient list -> relation
  }

type coefficient_block =
  { header_tokens : hidden list
  , field_program_tokens : hidden list
  , basis : basis_program
  , coefficients : coefficient list
  }

type lowered_block =
  { prefix_count : int
  , addresses : address list
  , tokens : hidden list
  }

(** Literal sequence law:
 *
 *   header_A @ program_A @ embeddings_A @
 *   header_B @ program_B @ embeddings_B @ ...
 *
 * Basis identity changes which already-selected function lowers a contiguous
 * span.  It never creates a model-side branch or an inferred table class. *)
type shared_autoencoder =
  { embed : hidden -> hidden
  , unembed : hidden -> hidden
  , encode : hidden list -> hidden list
  , decode : hidden list -> hidden list
  }

fun lower_block (model : shared_autoencoder)
                ({header_tokens, field_program_tokens, coefficients, ...}
                 : coefficient_block) : lowered_block =
  let
    val prefix = header_tokens @ field_program_tokens
    val embedded = List.map (fn coefficient => #embed model (#row coefficient))
  in
    { prefix_count = List.length prefix
    , addresses = List.map #address coefficients
    , tokens = prefix @ embedded
    }
  end

fun lower_document (model : shared_autoencoder)
                   (blocks : coefficient_block list) : hidden list =
  List.concat (List.map (fn block => #tokens (lower_block model block)) blocks)

(** These are the only learned autoencoder calls in the document path.  The
 * same shared modules and weights are used by autoembedding diagnostics,
 * training, evaluation, and deployment. *)
fun autoencode_document (model : shared_autoencoder)
                        (blocks : coefficient_block list) : hidden list =
  #decode model (#encode model (lower_document model blocks))

(** Autoembedding is not a local substitute model.  It applies the selected
 * production embedding/unembedding functions to independently sampled task
 * coefficients. *)
fun autoembed_block (model : shared_autoencoder)
                    ({coefficients, ...} : coefficient_block)
                    : coefficient list =
  List.map
    (fn {address, row} =>
      {address = address, row = #unembed model (#embed model row)})
    coefficients

(** A policy is an explicit operand.  There is no distinguished "public"
 * branch and no evaluator-only all-drop support law.  Evaluation may compare
 * only policies drawn from the training policy family, plus explicitly named
 * controls which cannot be presented as autoencoder performance. *)
type policy =
  { name : string
  , select : coefficient list -> coefficient list
  }

type policy_output =
  { policy : policy
  , target : coefficient_block
  , reconstruction : coefficient list
  }

fun measure_policy_output
      ({policy, target = {basis, coefficients, ...}, reconstruction}
       : policy_output) : relation =
  #task_relation basis (coefficients, reconstruction) @
  #rate_relation basis reconstruction

fun measure_every_policy (outputs : policy_output list) : relation list =
  List.map measure_policy_output outputs

(** Training-time evaluation is the same reduction at every checkpoint.  It
 * retains sample/program, policy, rate, and training-step axes before any
 * mean or variance is computed. *)
type checkpoint_outputs =
  { training_step : int
  , outputs : policy_output list
  }

fun measure_training_trajectory (checkpoints : checkpoint_outputs list)
                                : (int * relation list) list =
  List.map
    (fn {training_step, outputs} =>
      (training_step, measure_every_policy outputs))
    checkpoints

(** Secondary synthesis is deliberately absent from task_relation.  A source
 * may map selected coefficient outputs to images, videos, waveforms, or other
 * presentations only after the primary relation above has been retained. *)
