/** Minimal ambient declarations for packages without bundled types. */

declare module 'react-native-sound' {
  export default class Sound {
    constructor(name: string, basePath: string, onComplete?: (error: any) => void);
    static MAIN_BUNDLE: string;
    static setCategory(category: string, mixWithOthers?: boolean): void;
    play(onEnd?: () => void): void;
    stop(): void;
    release(): void;
    setVolume(value: number): void;
    setNumberOfLoops(value: number): void;
    isPlaying(): boolean;
  }
}

declare module 'react-native-keep-awake' {
  const KeepAwake: any;
  export default KeepAwake;
}
