// Mounts an SVG drawn in Python, shows each mark's note on hover and reports clicks on strategies.
export default function ({ data, parentElement, setTriggerValue }) {
  const figure = parentElement.querySelector(".figure");
  const note = parentElement.querySelector(".note");
  if (figure.shown !== data) {
    figure.innerHTML = data;
    figure.shown = data;
    const svg = figure.querySelector("svg");
    svg.style.maxWidth = `${svg.viewBox.baseVal.width * 1.35}px`;
    note.hidden = true;
  }
  figure.onpointermove = (event) => {
    const mark = event.target.closest("[data-tip]");
    note.hidden = !mark;
    if (!mark) return;
    note.textContent = mark.dataset.tip;
    const left = Math.min(event.clientX + 14, window.innerWidth - note.offsetWidth - 12);
    note.style.left = `${left}px`;
    note.style.top = `${event.clientY + 16}px`;
  };
  figure.onpointerleave = () => (note.hidden = true);
  figure.onclick = (event) => {
    const mark = event.target.closest("[data-pick]");
    if (mark) setTriggerValue("picked", mark.dataset.pick);
  };
}
