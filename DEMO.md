# Demo deployment (App Engine)

This repo can be deployed as a static frontend served by the FastAPI backend.

## Build the demo frontend

```bash
cd frontend
npm install
NEXT_PUBLIC_API_BASE_URL="" NEXT_PUBLIC_DEMO_MODE="true" npm run build
```

The build output lands in `frontend/out/`.

## Deploy to App Engine

```bash
gcloud app deploy app.yaml
```

## Notes

- `app.yaml` enables `DEMO_MODE`, which blocks pre-training, fine-tuning, reinforcement learning and inference endpoints.
- The UI disables those controls when hosted on `buildanllm.com` or when `NEXT_PUBLIC_DEMO_MODE=true`.
- If you use a different demo hostname, update `frontend/lib/demo.ts` or set `NEXT_PUBLIC_DEMO_MODE=true` at build time.

## The reinforcement learning page

The RL page teaches a supervised fine-tuned model to add 2-digit numbers with
GRPO. It needs the full app, not the demo build, because training runs on the
backend.

- **Select Model**: load an SFT checkpoint trained on the Arithmetic dataset.
  Loading it makes it the one active job until you press **Stop / Unload**.
- **Settings**: digits per number, problems per update, answers per problem,
  temperature, KL penalty (β) and max new tokens, which is set to fit the
  longest answer with the checkpoint's tokenizer. They can be changed only
  while training is paused.
- **Train**: **Start** runs updates until the target (300 by default),
  **Pause** and **Resume** work mid-run, and **Step** applies one update.
  **Sample only**, **Reset weights** and **Save checkpoint** work while paused.
  An optional automatic held-out check runs every N updates (try 50).
- **Latest Round**: every answer of the last round, its reward and advantage,
  with its tokens coloured green or red by advantage.
- **Progress**: the share of answers correct on the training problems,
  averaged over the last 10 updates, with the automatic check's score on
  unseen problems as a second line, and the drift from the starting model (KL).
- **Held-out Check**: the starting and current model on problems neither
  stage of training saw, labelled with how many updates it measured and the
  settings it used, and greyed once more updates are applied.

Answers are scored by one marker: 0.2 if the right number appears anywhere,
0.3 for the `<answer>` tags, and 1.0 more if the number inside them is right.
