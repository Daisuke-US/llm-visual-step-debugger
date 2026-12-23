// The running code (see buildInfo() in vite.config.ts).
declare module 'virtual:build-info' {
  const info: { version: string; branch: string; commit: string; date: string }
  export default info
}
