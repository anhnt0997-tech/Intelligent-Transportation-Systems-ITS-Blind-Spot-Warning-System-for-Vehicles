"use strict";

const tabs = [...document.querySelectorAll('[role="tab"]')];
const panels = tabs.map(tab => document.getElementById(tab.getAttribute("aria-controls")));
const players = panels.map(panel => panel.querySelector("iframe"));

function resize(frame) {
  if (frame.parentElement.hidden) return;
  const main = frame.contentDocument?.querySelector("main");
  if (main) frame.style.height = `${Math.ceil(main.getBoundingClientRect().height)}px`;
}

function select(index) {
  tabs.forEach((tab, i) => {
    const active = index === i;
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    if (!active) players[i].contentDocument?.querySelector("video")?.pause();
    panels[i].hidden = !active;
    if (active) resize(players[i]);
  });
}

players.forEach(frame => {
  let observer;
  frame.addEventListener("load", () => {
    observer?.disconnect();
    const main = frame.contentDocument?.querySelector("main");
    if (main) {
      observer = new ResizeObserver(() => resize(frame));
      observer.observe(main);
    }
    resize(frame);
  });
});

tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => select(index));
  tab.addEventListener("keydown", event => {
    const target = {ArrowLeft: 1-index, ArrowRight: 1-index, Home: 0, End: 1}[event.key];
    if (target === undefined) return;
    event.preventDefault();
    select(target);
    tabs[target].focus();
  });
});
