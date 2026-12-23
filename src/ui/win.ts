// The app can render a page into a pop-out window (see popout.tsx). Code that needs a window (animation frames,
// ResizeObserver, pixel ratio, new elements) must use the window its element lives in, not the main window:
// otherwise a pop-out's 3D view stops when the main window is minimized, and its sizes and pixel ratio are wrong.

/** The window an element lives in: the main window or a pop-out. */
export function winOf(n: Node | null | undefined): Window & typeof globalThis {
  return (n?.ownerDocument?.defaultView ?? window) as Window & typeof globalThis
}
