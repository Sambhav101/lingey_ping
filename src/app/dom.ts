/** Small DOM helpers shared by the page's modules. */

/** The element with this id; a missing one is a broken page, so say which. */
export function element<T extends HTMLElement = HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`missing #${id}`);
  return found as T;
}
