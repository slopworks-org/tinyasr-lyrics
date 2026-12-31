/**
 * Sample-accurate single-track Web Audio player for the user's original file.
 * Uses AudioContext.currentTime (~0.02 ms resolution) so the 60/120fps word
 * cursor glides smoothly without HTMLMediaElement's ~250 ms timer stutter.
 */
export class TrackPlayer {
  private ctx: AudioContext | null = null;
  private buffer: AudioBuffer | null = null;
  private node: AudioBufferSourceNode | null = null;

  private playing = false;
  private startedAtCtxTime = 0;
  private offsetSec = 0;
  private trackDuration = 0;
  private endedListener: (() => void) | null = null;

  public onEnded?: () => void;

  get duration(): number {
    return this.trackDuration;
  }

  get isPlaying(): boolean {
    return this.playing;
  }

  get currentTime(): number {
    if (!this.playing || !this.ctx) return this.offsetSec;
    const outLat = Math.min(
      0.3,
      (this.ctx as AudioContext & { outputLatency?: number }).outputLatency ||
        0,
    );
    const elapsed = Math.max(
      0,
      this.ctx.currentTime - this.startedAtCtxTime - outLat,
    );
    return Math.min(this.trackDuration, this.offsetSec + elapsed);
  }

  async loadFile(file: File): Promise<void> {
    this.stop();
    if (!this.ctx) {
      this.ctx = new AudioContext();
    }
    const ab = await file.arrayBuffer();
    this.buffer = await this.ctx.decodeAudioData(ab);
    this.trackDuration = this.buffer.duration;
    this.offsetSec = 0;
  }

  async play(fromSec?: number): Promise<void> {
    if (!this.ctx || !this.buffer) return;
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }
    const target =
      fromSec !== undefined
        ? Math.max(0, Math.min(Math.max(0, this.trackDuration - 0.03), fromSec))
        : this.offsetSec;
    this.teardownNode();

    const node = this.ctx.createBufferSource();
    node.buffer = this.buffer;
    node.connect(this.ctx.destination);
    this.node = node;

    const startTime = this.ctx.currentTime + 0.01;
    this.startedAtCtxTime = startTime;
    this.offsetSec = target;
    this.playing = true;

    const handleEnded = () => {
      if (this.node !== node) return;
      if (this.playing && this.currentTime >= this.trackDuration - 0.12) {
        this.playing = false;
        this.offsetSec = 0;
        this.teardownNode();
        this.onEnded?.();
      }
    };
    this.endedListener = handleEnded;
    node.addEventListener("ended", handleEnded, { once: true });

    node.start(startTime, target);
  }

  pause(): void {
    if (!this.playing) return;
    this.offsetSec = this.currentTime;
    this.playing = false;
    this.teardownNode();
  }

  stop(): void {
    this.playing = false;
    this.offsetSec = 0;
    this.teardownNode();
  }

  seek(sec: number): void {
    const clamped = Math.max(0, Math.min(this.trackDuration, sec));
    if (this.playing) {
      void this.play(clamped);
    } else {
      this.offsetSec = clamped;
    }
  }

  private teardownNode(): void {
    if (!this.node) return;
    try {
      if (this.endedListener) {
        this.node.removeEventListener("ended", this.endedListener);
      }
      this.node.stop();
      this.node.disconnect();
    } catch {
      // already stopped
    }
    this.endedListener = null;
    this.node = null;
  }
}
