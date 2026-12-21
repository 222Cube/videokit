// dsh-videokit — DeepSeek Harness Host plugin.
// Registers one tool, `videokit`, that calls the local Python package through bridge.py.
// No model API calls: all work is local frame sampling / hashing / tracking / OCR.
import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const BRIDGE = path.join(ROOT, 'bridge.py');

export const inject = ['tools'];

// Optional dev convenience: when this repo is a checkout inside its author's
// workspace, the hand-installed dependencies sit in a sibling 工具库 folder.
// For normal installs just `pip install -r requirements.txt`.
function childEnv() {
  const extras = [
    path.join(ROOT, '..', '..', '工具库', 'pylibs'),
    path.join(ROOT, '..', '..', '工具库', 'pylib_img'),
  ].filter((p) => existsSync(p));
  const pp = [process.env.PYTHONPATH || '', ...extras].filter(Boolean).join(path.delimiter);
  return { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1', ...(pp ? { PYTHONPATH: pp } : {}) };
}

function runPython(action, params, config) {
  return new Promise((resolve, reject) => {
    const py = (config && config.python) || process.env.VIDEOKIT_PYTHON || 'python';
    execFile(py, [BRIDGE, String(action), JSON.stringify(params || {})], {
      encoding: 'utf8',
      timeout: 200000,
      maxBuffer: 32 * 1024 * 1024,
      windowsHide: true,
      env: childEnv(),
    }, (err, stdout, stderr) => {
      if (err) {
        const detail = String(stderr || '').trim().slice(-2000);
        reject(new Error('videokit Python failed: ' + (detail || err.message)));
        return;
      }
      try {
        resolve(JSON.parse(stdout));
      } catch (e) {
        reject(new Error('videokit Python returned invalid JSON: ' + String(stdout).slice(0, 500)));
      }
    });
  });
}

const PARAMETERS = {
  type: 'object',
  properties: {
    action: {
      type: 'string',
      enum: ['scan', 'revisit', 'track', 'ocr', 'analyze', 'audio'],
      description: 'scan: sample and dHash-dedupe a video, with a token estimate. revisit: sample a [t0,t1] window. track: follow one object from a first-frame bbox. ocr: read text from an image, or from a video crop. analyze: scan + optional track + audio features, returned as a short text digest. audio: low-fi audio tokens (50 ms DSP feature blocks) with highlights.',
    },
    video: { type: 'string', description: 'Path to a local video file (scan/revisit/track/analyze).' },
    fps: { type: 'number', description: 'Sampling fps. Default: 1 for scan; 8 for revisit; 10 for track.' },
    threshold: { type: 'number', description: 'dHash Hamming threshold (0–64). A frame is kept if it differs from the last kept frame by at least this much. Default 8.' },
    budget_frames: { type: 'number', description: 'scan: budget-aware mode (0.1.2). Probe densely at candidate_fps, then keep at most this many frames — more where visual change is dense, a small floor for temporal coverage. Overrides fixed fps/threshold mode.' },
    candidate_fps: { type: 'number', description: 'scan with budget_frames: dense low-res probe fps (default 4).' },
    t0: { type: 'number', description: 'revisit window start in seconds.' },
    t1: { type: 'number', description: 'revisit window end in seconds.' },
    bbox: { type: 'array', items: { type: 'number' }, description: '[x0,y0,x1,y1] normalized to 0..1 on the first frame. Required for track; optional for analyze; used by ocr when a video+t crop is given.' },
    image: { type: 'string', description: 'Path to a still image for action=ocr.' },
    t: { type: 'number', description: 'Timestamp in seconds for an ocr crop around bbox.' },
    pad: { type: 'number', description: 'OCR crop padding multiplier around bbox (default 1.5).' },
    scan_fps: { type: 'number', description: 'analyze: scan sampling fps (default 1).' },
    track_fps: { type: 'number', description: 'analyze: tracking fps (default 10).' },
    with_audio: { type: 'boolean', description: 'scan: add estimated audio tokens (20 tokens/s).' },
    max_rows: { type: 'number', description: 'track/audio: max rows/highlights to return (default 30 for track; 12 for audio).' },
  },
  required: ['action'],
  additionalProperties: false,
};

const OUTPUT = {
  schema: { type: 'object', properties: {}, additionalProperties: true },
  render: (_args, value) => [{
    type: 'text',
    text: typeof value === 'string' ? value : JSON.stringify(value),
  }],
};

const TOOL = {
  name: 'videokit',
  description: 'Cheap local video inspection (no model calls). Performs dHash key-frame sampling with token estimates, high-fps window revisits, OpenCV object tracking, local OCR, low-fi audio tokens (50 ms DSP features) and compact text digests. Use it to look at selected seconds of a video instead of reading every frame.',
  parameters: PARAMETERS,
  output: OUTPUT,
  timeoutMs: 220000,
  async execute(args, _ctx) {
    const a = args && typeof args === 'object' ? args : {};
    if (!a.action) throw new Error('videokit: action is required');
    const { action, ...params } = a;
    const out = await runPython(action, params, this && this.config);
    if (out && out.ok === false) throw new Error(out.error || 'videokit failed');
    return out;
  },
};

export function apply(ctx, config = {}) {
  const tool = { ...TOOL, execute: (args) => runPython(args && args.action, args || {}, config).then((out) => {
    if (out && out.ok === false) throw new Error(out.error || 'videokit failed');
    return out;
  }) };
  ctx.effect(() => ctx.tools.register(tool));
}
