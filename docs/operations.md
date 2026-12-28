# Running the app as a service

## Start it

```bash
docker build -t hpa .
docker run -p 8501:8501 --memory 1g --read-only --tmpfs /tmp -e HOME=/tmp \
  --cap-drop ALL --security-opt no-new-privileges hpa
```

Then open http://localhost:8501. The image runs as an ordinary user, and CI starts it with exactly
these limits. `/_stcore/health` answers `ok` while the server is up.

Put it behind HTTPS. Phone cameras and people's handwriting should not travel unencrypted.

**Streamlit Community Cloud** needs no container: choose the repository, the branch `main` and the
file `app.py`. It installs `requirements.txt`.

## What it keeps

Nothing. Photos, strokes and questionnaire answers live in memory for one browser session. They are
never written to disk or to the log.

## Limits

| Limit | Value | Where |
|---|---|---|
| Upload size | 20 MB | `.streamlit/config.toml` |
| Image size once unpacked | 60 million pixels | `MAX_PIXELS` |
| Image formats | JPEG and PNG | `FORMATS` |
| Points in one on-screen sample | 20,000 | `MAX_SAMPLES` |
| Measurements at the same time | 2 | `service.MAX_AT_ONCE` |
| Wait before "please try again" | 20 seconds | `service.WAIT_SECONDS` |

There is no limit on requests from one address. A public deployment should get one from its proxy.

## Logs

One JSON object per line on standard error:

```json
{"time": "2026-12-28T11:30:00+0530", "level": "INFO", "event": "measured", "kind": "photo", "waited_ms": 0, "took_ms": 1300, "outcome": "ok"}
```

| Event | Meaning | Look into it when |
|---|---|---|
| `measured` | A measurement ended as `ok`, `doubtful`, `unreadable` or `failed` | `doubtful` and `unreadable` rise, or `failed` appears |
| `busy` | Someone was turned away | It happens at all: raise the limit or add a server |
| `unexpected_error` | A bug. The visitor saw the same `code` | Always |

Errors are logged by type and place, without their message, because a message can quote what a
visitor sent.

## Updating packages

`requirements.lock` fixes exact versions with checksums. CI checks them for known vulnerabilities on
every push and every Monday. The command to rebuild the file is in its first lines.
