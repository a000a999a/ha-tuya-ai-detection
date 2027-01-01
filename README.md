# ha-tuya-ai-detection

Human and animal detection service for the [ha-tuya-cameras](https://github.com/a000a999a/ha-tuya-cameras) integration.

Runs a local YOLOv8 inference service (YOLOv8s by default) that receives motion event images from `tuya_cameras` and reports whether they show a person or an animal. The integration then alerts only when a person is detected or, if you enable it for a camera, an animal.

---

## How it works

```
Tuya MQTT motion event (with image)
        │
        ▼
tuya_cameras (HA integration)
        │  POST image
        ▼
ai-detection service  ──── YOLOv8s inference ────▶  {human, confidence, animals, image}
        │
        ▼
tuya_cameras:
  human detected  → send email with the image
  animal detected → send email if animal detection is enabled for that camera
  neither         → discard silently
  service error   → send email with original image (fail-open)
  no image        → discard silently
```

---

## Requirements

- Docker + Docker Compose
- **~2.6 GB disk** for the image, which uses the CPU-only PyTorch build
- ~0.5 GB RAM at runtime
- CPU-only — no GPU required (see [Hardware recommendations](#hardware-recommendations))

**This repo does not install Docker for you** — it assumes Docker + Docker Compose are already
available on the machine you're running it on. Whether that's a 1-step or 2-step setup for you
depends on what you're starting from:

- **Already have Docker/Docker Compose on this machine?** (common if you also run Home Assistant
  itself in Docker) → **1 step**: clone this repo and `docker compose up -d` below.
- **Linux machine without Docker** (bare install, or Home Assistant Supervised on Debian)? →
  **2 steps**: install Docker + Docker Compose first
  ([docs.docker.com/engine/install](https://docs.docker.com/engine/install/)), *then* the same
  clone + `docker compose up -d` below.
- **Home Assistant OS** (e.g. Home Assistant Green / Yellow, or a Raspberry Pi running HA OS)?
  HA OS does not let you install Docker or run your own containers next to it, so the service
  **cannot run on that box**. Run it on a second machine on the same network and point the
  integration at it (see *Network exposure* below).

---

## Hardware recommendations

The service checks up to 4 images per motion event, so speed per image matters more than
anything else. Measured and estimated speed per image:

| Machine | YOLOv8s (default) | YOLOv8n (`AI_MODEL=yolov8n.pt`) | Recommendation |
|---|---|---|---|
| Modern 8-core mini PC (measured: Ryzen 9 7940HS, 8 cores) | ~35 ms | ~15 ms | Plenty of headroom |
| Intel N100-class mini PC, 4 cores | ~200–300 ms (estimate) | ~70–100 ms (estimate) | **Recommended minimum** |
| Raspberry Pi 5 | ~0.5–1 s (estimate, untested) | faster, untested | Use YOLOv8n, or run the service on another machine |

- **RAM:** 8 GB total is comfortable for Home Assistant plus this service.
- **Disk:** an SSD with 128 GB+, of which ~2.6 GB is this image.
- **GPU:** not needed. An NVIDIA GPU can be used (see [Extending](#extending)) but brings little
  for a few images per motion event.
- **Timeout:** the integration waits up to 5 s per image. On slow hardware, several cameras
  firing at once can queue up past that; the alert is then sent without AI filtering
  (fail-open), so nothing is lost, but it may be a false alarm.

For the whole suite (Home Assistant, cameras, watering, network) see
[Hardware recommendations in Tuya Home Core](https://github.com/a000a999a/ha-tuya-home-core#hardware-recommendations).

`ha-tuya-cameras` (the main integration) never requires Docker — this AI service is the only
piece of the solution that does, and only if you want human or animal detection. Everything else
(motion alerts, SD monitoring, email delivery) works fully without it.

---

## Setup

### 1. Clone and start the service

```bash
git clone https://github.com/a000a999a/ha-tuya-ai-detection
cd ha-tuya-ai-detection
docker compose up -d
```

This downloads the ready-made image for x86-64 from `ghcr.io/a000a999a/ha-tuya-ai-detection`,
with both YOLOv8 models included. To stay on a fixed version, set `AI_VERSION` (e.g.
`AI_VERSION=1.0.0`) in a `.env` file.

On other hardware such as a Raspberry Pi, or to use your own changes, build the image yourself
(untested on ARM):

```bash
docker compose up -d --build
```

To use the faster, less accurate YOLOv8n on slow hardware:

```bash
AI_MODEL=yolov8n.pt docker compose up -d   # or put AI_MODEL=yolov8n.pt in a .env file
```

### 2. Verify it is running

```bash
curl http://localhost:8000/health
# {"status":"ok","model":"yolov8s"}
```

### 3. Configure tuya_cameras

In Home Assistant:  
**Settings → Devices & Services → Tuya Cameras → Configure → AI Detection**

- Enable AI detection: ✓
- Inference service URL: `http://localhost:8000`

The options flow validates `/health` before saving.

**Network exposure:** the service has no authentication, so by default it listens on
`127.0.0.1` only — which works when Home Assistant runs on the same host (host
networking or HA OS add-on style setups). If Home Assistant runs on a different
machine, bind it to this host's LAN address instead and use that address as the
inference service URL:

```bash
AI_BIND_ADDR=192.168.x.y docker compose up -d   # or put AI_BIND_ADDR=... in a .env file
```

Never forward port 8000 on your router or expose it outside your LAN.

---

## API

### `GET /health`

Returns `{"status": "ok", "model": "yolov8s"}` when the service is ready (the model name follows
`AI_MODEL`).

### `POST /analyze`

**Request:** multipart form with field `file` — a JPEG image.

**Response:**

```json
{
  "human": true,
  "confidence": 0.874,
  "animals": ["cat"],
  "annotated_image_b64": "<base64-encoded JPEG>"
}
```

| Field | Type | Description |
|---|---|---|
| `human` | bool | `true` if a person was detected at or above the 0.60 confidence threshold |
| `confidence` | float | Highest person confidence at or above the threshold (0–1); `0.0` if no person was detected |
| `animals` | list of strings | Animals detected at or above the threshold, each listed once; empty if none |
| `annotated_image_b64` | string | The submitted image re-encoded as a base64 JPEG. Despite the field name, no bounding boxes are drawn |

---

## Model

- **Model:** YOLOv8s (small) by default; YOLOv8n (nano) via `AI_MODEL=yolov8n.pt`
- **Confidence threshold:** 0.60 (hardcoded)
- **Person:** COCO class 0
- **Animals:** COCO classes 14–23 (bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe)

### Why YOLOv8s

YOLOv8n was the original default. A comparison over seven days of real motion snapshots
(~2,700 motion events, 7 cameras) showed YOLOv8n regularly scoring real people just below the
0.60 threshold in hard conditions: night-time infrared images, faces covered by a motorcycle
helmet or hood, people very close to the lens or only half in frame. Counted per visit,
YOLOv8n missed 8 visits by real people that YOLOv8s caught; YOLOv8s missed 3 that YOLOv8n
caught. YOLOv8s is about 2–3× slower, which on a modern CPU is still well under a second per
motion event.

Neither model is perfect: both occasionally score static objects in empty night-time scenes
as a person, and YOLOv8s adds a few such false alarms per week on some cameras.

---

## Extending

To try another model (e.g. `yolov8m.pt`), set `AI_MODEL=yolov8m.pt`; models not baked into the
image are downloaded on first start, which needs internet access. Larger models are
noticeably slower on CPU.

To run on an NVIDIA GPU, build the image yourself without the CPU-only PyTorch step in
`service/Dockerfile`, give the container GPU access (NVIDIA Container Toolkit plus a
`deploy.resources.reservations.devices` entry in `docker-compose.yml`) and pass `device="cuda"`
in the `model(...)` call in `service/main.py`.

---

## License

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See
[LICENSE](LICENSE).

It uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and its pretrained
YOLOv8 models, which Ultralytics offers under AGPL-3.0 or a commercial
[Enterprise License](https://www.ultralytics.com/license).
