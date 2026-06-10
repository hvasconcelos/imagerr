# Applications (QA harnesses)

The CLI and the HTTP server are development/QA harnesses on the engine. They
build by default; release builds of the library can drop them
(`-DIMAGERR_BUILD_CLI=OFF -DIMAGERR_BUILD_SERVER=OFF`, which also removes the
cpp-httplib dependency entirely).

## imagerr-cli

```
imagerr-cli generate "prompt" [--model SPEC] [--out FILE.png]
    [--size WxH] [--steps N] [--seed N] [--quantize 4|8]
imagerr-cli edit "prompt" --image FILE [--image FILE]... [same flags]
imagerr-cli dump-weights COMPONENT [--model SPEC]
```

- `--model` accepts a local diffusers-layout directory or an HF repo id
  (default `black-forest-labs/FLUX.2-klein-4B`; the HF cache is reused,
  otherwise it downloads ~16 GB).
- `generate` defaults to 1024×1024, 4 steps. Sizes round down to multiples
  of 16.
- `edit` conditions on one or more reference images; without `--size` the
  output takes the first reference's dimensions. References larger than the
  model's expectations are top-left-cropped to a multiple of 16.
- `--quantize 4|8` quantizes the DiT and text-encoder linears at load
  (see [quantization.md](quantization.md)).
- `dump-weights transformer|vae|text_encoder` prints every tensor's
  key/shape/dtype — useful when checking checkpoint compatibility.

Examples:

```sh
build/imagerr-cli generate "a photo of a red cube on a blue table" --out cube.png
build/imagerr-cli edit "make the cube green" --image cube.png --out green.png
build/imagerr-cli generate "a castle at dawn" --size 1024x1024 --quantize 4
```

## imagerr (HTTP server)

```
imagerr [--model SPEC] [--host 127.0.0.1] [--port 8080]
```

OpenAI Images API shape. Requests serialize onto the engine's single GPU
worker; concurrent requests queue (no batching).

| Endpoint | Description |
|---|---|
| `GET /health` | 200 once the model loaded, 503 on load failure |
| `GET /v1/models` | model listing |
| `POST /v1/images/generations` | JSON body, base64 PNG response |
| `POST /v1/images/edits` | multipart or JSON, base64 PNG response |

### Generations

```sh
curl -s localhost:8080/v1/images/generations \
  -d '{"prompt": "a red cube on a blue table", "size": "1024x1024", "seed": 7, "steps": 4}'
# -> {"created": 0, "data": [{"b64_json": "<base64 PNG>"}]}
```

### Edits

Multipart (OpenAI-style):

```sh
curl -s localhost:8080/v1/images/edits \
  -F prompt="make the cube yellow" \
  -F image=@cube.png \
  -F size="512x512"
```

or JSON with base64-encoded reference images:

```sh
curl -s localhost:8080/v1/images/edits \
  -d "{\"prompt\": \"make the cube yellow\", \"images\": [\"$(base64 -i cube.png)\"]}"
```

Errors come back as `{"error": {"message", "type"}}` with 400/500 status.
