# JCR-MMR-002 media gateway fetcher

`jcheng_learning.lerobot.jcr_mmr_002_media_gateway.JcrMmr002MediaGateway` resolves a sealed
JCR-MMR-002 `media_reference` through the token media gateway, ported from B3
`lerobot-jcr-mmr-002` `robots/jcr-mmr-002/recording.py`. It uses only the standard library and
numpy.

```python
from jcheng_learning.lerobot.jcr_mmr_002_media_gateway import JcrMmr002MediaGateway

fetch = JcrMmr002MediaGateway("https://jcr-mmr-002-gateway.example", secret)
image = fetch(reference)      # HWC uint8 for rgb8, HxWx1 uint16 for z16
```

## Gateway contract

1. `POST <base>/v1/resolve` with `Authorization: Bearer <secret>` and
   `{"media_reference": {...}}`; the reference is normalized first (`schema` and
   `type` removed, `sha256` → `sha256_hex`, string `kind` /
   `timestamp_quality` → the numeric enum).
2. The response must carry an absolute `fetch_path`; a full URL is rejected so
   the client cannot be redirected to another host.
3. `GET <base><fetch_path>` returns the payload (at most `max_bytes`, default
   64 MiB).

## Verification and decoding

- `content_size_bytes` (when non-zero) and `sha256`/`sha256_hex` must match;
  mismatches raise `MEDIA_SIZE_MISMATCH` / `MEDIA_HASH_MISMATCH`.
- `rgb8` requires exactly `height × width × 3` bytes; `z16` requires
  `height × width × 2` and a positive `depth_unit_m`.
- Other encodings raise `MEDIA_UNRESOLVABLE`.

## Retries

4xx responses are deterministic media/auth/hash failures: the gateway error
code and message are preserved and the request is not retried. 5xx, connection
and timeout errors are retried `max_retries` times (default 2) with
`retry_sleep_s` between attempts.

`__call__(reference) -> np.ndarray` is structurally compatible with the
`MediaFetcher` callable used by the projected-episode writer, so it can be
passed as `media_fetcher=` once the conversion path is installed. The secret is
only sent in the Authorization header and is never logged.
