"""Result file extensions per format (OUTPUT_FORMATS).
Layer: service (pure constant, no I/O).

Moved out of the old whisper_server.py so the app package (write_summary) does not import
whisper_server.py and create cycles. whisper_server.py imports the same dict from here.
No dependencies. Change the set of formats only together with render() and the formats parsing in the server.
"""

OUTPUT_FORMATS = {"md": ".md", "txt": ".txt", "srt": ".srt", "vtt": ".vtt", "json": ".json"}
