import type { StageVisualState } from '../types/telemetry';

export interface EmojiAssetEntry {
  state: StageVisualState;
  src: string;
  file: string;
  alt: string;
  stageTitle: string;
  sourceName: string;
}

export const EMOJI_ASSETS: Record<StageVisualState, EmojiAssetEntry> = {
  idle: {
    state: 'idle',
    src: '/emojis/idle.png',
    file: 'idle.png',
    alt: 'Open hand ready for gestures',
    stageTitle: 'Idle',
    sourceName: 'Hand with Fingers Splayed',
  },
  absent: {
    state: 'absent',
    src: '/emojis/absent.png',
    file: 'absent.png',
    alt: 'Sleeping face while nobody is present',
    stageTitle: 'Sleeping',
    sourceName: 'Sleeping Face',
  },
  wave: {
    state: 'wave',
    src: '/emojis/wave.png',
    file: 'wave.png',
    alt: 'Waving hand',
    stageTitle: 'Waving',
    sourceName: 'Waving Hand',
  },
  push: {
    state: 'push',
    src: '/emojis/push.png',
    file: 'push.png',
    alt: 'Raised hand pushing forward',
    stageTitle: 'Pushing',
    sourceName: 'Raised Hand',
  },
  pull: {
    state: 'pull',
    src: '/emojis/pull.png',
    file: 'pull.png',
    alt: 'Palm up beckoning hand',
    stageTitle: 'Pulling',
    sourceName: 'Palm Up Hand',
  },
  hold: {
    state: 'hold',
    src: '/emojis/hold.png',
    file: 'hold.png',
    alt: 'Steady raised back of hand',
    stageTitle: 'Holding',
    sourceName: 'Raised Back of Hand',
  },
  double_tap: {
    state: 'double_tap',
    src: '/emojis/double_tap.png',
    file: 'double_tap.png',
    alt: 'Index finger tapping',
    stageTitle: 'Double Tap',
    sourceName: 'Index Pointing Up',
  },
  orbit: {
    state: 'orbit',
    src: '/emojis/orbit.png',
    file: 'orbit.png',
    alt: 'OK hand tracing an orbit',
    stageTitle: 'Orbiting',
    sourceName: 'OK Hand',
  },
  swipe: {
    state: 'swipe',
    src: '/emojis/swipe.png',
    file: 'swipe.png',
    alt: 'Hand swiping right',
    stageTitle: 'Swiping',
    sourceName: 'Backhand Index Pointing Right',
  },
  calibrating: {
    state: 'calibrating',
    src: '/emojis/calibrating.png',
    file: 'calibrating.png',
    alt: 'Ear listening during room adaptation',
    stageTitle: 'Listening…',
    sourceName: 'Ear',
  },
};

export const ALL_EMOJI_ENTRIES: readonly EmojiAssetEntry[] = Object.values(EMOJI_ASSETS);
