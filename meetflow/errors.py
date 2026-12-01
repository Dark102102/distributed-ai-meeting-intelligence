"""Error types. Workers retry TransientError; PermanentError marks the meeting as failed."""


class MeetflowError(Exception):
    """Base class for service errors."""


class TransientError(MeetflowError):
    """A temporary failure (lock contention, unavailable dependency); the task is retried."""


class PermanentError(MeetflowError):
    """A failure that retrying will not fix; the meeting is marked failed with this message."""


class AudioValidationError(PermanentError):
    """The uploaded file is not a readable WAV/MP3 recording."""


class AudioProcessingError(PermanentError):
    """ffmpeg could not decode or convert the audio."""


class MalformedModelOutput(PermanentError):
    """The extraction model did not return usable JSON."""


class StitchError(PermanentError):
    """Chunk transcripts are missing or inconsistent."""


class LockNotAcquired(TransientError):
    """Another worker holds the coordinator lock for this meeting."""
