// Translation of engine messages (which are English) by a table of patterns. Used by every dictionary except en.

export type EngineTable = [RegExp, string | ((...m: string[]) => string)][]

/** A translator that uses the first pattern that matches, and leaves the message as it is when none does. */
export function engineFrom(table: EngineTable): (s: string) => string {
  return (s: string) => {
    for (const [re, to] of table) {
      const m = s.match(re)
      if (m) return typeof to === 'string' ? to : to(...m)
    }
    return s
  }
}
