"""Complete an already aligned terminal phone's source-bound greedy run.

This is an opt-in producer operation, not a word/occurrence acceptance rule.
The producer must establish a unique complete target occurrence and its physical
upper bound. No blank, other phone, next occurrence or target index is skipped.
"""
import hashlib
import weakref

import numpy as np


class _SourceBinding:
    __slots__ = ("__weakref__",)


_bindings = weakref.WeakKeyDictionary()


def _sha(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _array(array, ndim):
    return isinstance(array, np.ndarray) and array.dtype == np.float32 and array.ndim == ndim and \
        array.size > 0 and array.flags.c_contiguous and bool(np.isfinite(array).all())


def bind_terminal_run_source(probabilities, source_audio, *, source_start_sample,
                            source_end_sample, source_sha256, producer_sha256,
                            model_sha256, phonetics_helper_sha256, frame_step_samples,
                            occurrence_start_sample, occurrence_end_sample):
    """Bind actual producer arrays and pins, without pretending to attest inference.

    Call immediately on the producer's own q and full decoded source. A copied
    binding/array, changed bytes or different producer cannot reuse this binding.
    The caller owns verification of the model and physical occurrence; hashes
    supplied by untrusted saved JSON are not an inference attestation.
    """
    if not _array(probabilities, 2) or probabilities.shape[1] < 2 or \
            bool((probabilities < 0).any()) or bool((probabilities > 1).any()) or \
            not _array(source_audio, 1):
        raise ValueError("invalid_terminal_run_arrays")
    values = (source_start_sample, source_end_sample, occurrence_start_sample,
              occurrence_end_sample, frame_step_samples)
    if not all(_integer(value) for value in values) or frame_step_samples <= 0 or \
            not 0 <= source_start_sample <= occurrence_start_sample < occurrence_end_sample <= source_end_sample <= len(source_audio):
        raise ValueError("invalid_terminal_run_source_geometry")
    if not all(_hash(value) for value in (source_sha256, producer_sha256, model_sha256,
                                        phonetics_helper_sha256)) or _sha(source_audio) != source_sha256:
        raise ValueError("terminal_run_source_or_producer_binding_mismatch")
    # The pinned producer owns its output frame count; feature extraction may
    # leave a partial input frame or produce a partial final model frame. Never
    # infer sample identity by rounding q length back into a source duration.
    binding = _SourceBinding()
    _bindings[binding] = {
        "q": weakref.ref(probabilities), "source": weakref.ref(source_audio),
        "q_shape": tuple(probabilities.shape), "source_length": len(source_audio),
        "q_sha256": _sha(probabilities), "source_sha256": source_sha256,
        "source_start_sample": int(source_start_sample), "source_end_sample": int(source_end_sample),
        "occurrence_start_sample": int(occurrence_start_sample),
        "occurrence_end_sample": int(occurrence_end_sample), "frame_step_samples": int(frame_step_samples),
        "producer_sha256": producer_sha256, "model_sha256": model_sha256,
        "phonetics_helper_sha256": phonetics_helper_sha256,
    }
    return binding


def complete_terminal_phone_run(path, labels, probabilities, *, binding, source_audio,
                                producer_sha256, model_sha256, phonetics_helper_sha256,
                                upper_frame_exclusive):
    """Return a separate completed path/audit; leave the original path untouched.

    Endpoints are exclusive q-frame indexes; sourceupper is an absolute source
    sample. This never approves a word or changes a phonetic probability gate.
    A terminal run reaching the physical limit without a terminating model frame
    is not certified complete. Earlier same-label target reuse is ambiguous.
    """
    state = _bindings.get(binding) if isinstance(binding, _SourceBinding) else None
    if state is None or state["q"]() is not probabilities or state["source"]() is not source_audio:
        raise ValueError("unbound_or_cloned_terminal_run_source")
    if not _array(probabilities, 2) or tuple(probabilities.shape) != state["q_shape"] or \
            not _array(source_audio, 1) or len(source_audio) != state["source_length"] or \
            state["producer_sha256"] != producer_sha256 or state["model_sha256"] != model_sha256 or \
            state["phonetics_helper_sha256"] != phonetics_helper_sha256 or \
            _sha(probabilities) != state["q_sha256"] or _sha(source_audio) != state["source_sha256"]:
        raise ValueError("terminal_run_source_matrix_or_producer_changed")
    sourceupper = min(state["source_end_sample"], state["occurrence_end_sample"])
    upper = min(len(probabilities), (sourceupper - state["source_start_sample"]) // state["frame_step_samples"])
    if not _integer(upper_frame_exclusive) or upper_frame_exclusive != upper or not 0 < upper <= len(probabilities):
        raise ValueError("terminal_run_upper_bound_changed")
    if not isinstance(labels, (list, tuple)) or not labels or \
            any(not _integer(label) or not 0 < label < probabilities.shape[1] for label in labels) or \
            not isinstance(path, (list, tuple)) or not path:
        raise ValueError("invalid_terminal_target_or_path")
    original = []
    for item in path:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not all(_integer(x) for x in item):
            raise ValueError("invalid_terminal_target_or_path")
        frame, target = map(int, item)
        if not 0 <= frame < len(probabilities) or not 0 <= target < len(labels) or \
                (original and (frame <= original[-1][0] or target < original[-1][1])):
            raise ValueError("invalid_terminal_target_or_path")
        original.append((frame, target))
    if {target for _, target in original} != set(range(len(labels))):
        raise ValueError("incomplete_earlier_target_path")
    terminal_index = len(labels) - 1
    terminal_frames = [frame for frame, target in original if target == terminal_index]
    first, last = terminal_frames[0], terminal_frames[-1]
    if terminal_frames != list(range(first, last + 1)) or last >= upper or \
            state["source_start_sample"] + first * state["frame_step_samples"] < state["occurrence_start_sample"]:
        raise ValueError("terminal_path_outside_owned_occurrence")
    label = int(labels[-1])
    greedy = probabilities.argmax(axis=1)
    audit = {"original_end": last + 1, "extended_end": last + 1, "label": label,
             "sourceupper": sourceupper, "upper_frame_exclusive": upper,
             "source_start_sample": state["source_start_sample"],
             "source_end_sample": state["source_end_sample"],
             "matrix_sha256": state["q_sha256"], "source_sha256": state["source_sha256"],
             "producer_sha256": producer_sha256, "model_sha256": model_sha256,
             "phonetics_helper_sha256": phonetics_helper_sha256,
             "original_path": list(original), "completed_path": list(original),
             "reason": "terminal_anchor_is_not_unique_greedy_label"}
    if int(greedy[last]) != label or probabilities[last, label] <= np.max(np.delete(probabilities[last], label)):
        return audit
    run_first = last
    while run_first > 0 and int(greedy[run_first - 1]) == label:
        run_first -= 1
    if state["source_start_sample"] + run_first * state["frame_step_samples"] < state["occurrence_start_sample"] or \
            any(target != terminal_index and labels[target] == label and frame >= run_first
                for frame, target in original):
        raise ValueError("terminal_run_reuses_earlier_or_unowned_occurrence")
    end = last + 1
    while end < len(probabilities) and int(greedy[end]) == label:
        if probabilities[end, label] <= np.max(np.delete(probabilities[end], label)):
            raise ValueError("ambiguous_terminal_greedy_label")
        end += 1
    # A same-label continuation across a source/edit/next-occurrence bound is
    # not made safe by truncating it at that bound.
    if end >= upper:
        raise ValueError("terminal_run_has_no_termination_inside_source_upper_bound")
    audit.update(extended_end=end, completed_path=original + [(frame, terminal_index)
                 for frame in range(last + 1, end)], reason="same_greedy_terminal_run_completed")
    return audit
