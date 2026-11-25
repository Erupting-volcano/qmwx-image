"use strict";

// Regression guard: choosing a video must not erase already selected photos.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

class Element {
  constructor(tagName) {
    this.tagName = tagName;
    this.children = [];
    this.listeners = {};
    this.attributes = {};
    this.value = "";
    this.hidden = false;
    this.files = [];
    this._text = "";
    this.classList = { add() {}, remove() {}, toggle() {} };
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((item) => item.textContent).join(""); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this._text = ""; this.children = nodes; }
  addEventListener(type, listener) { this.listeners[type] = listener; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  removeAttribute(name) { delete this.attributes[name]; }
  querySelectorAll() { return []; }
  focus() {}
  scrollIntoView() {}
  getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 }; }
}

async function main() {
  const root = path.join(__dirname, "..");
  const html = fs.readFileSync(path.join(root, "app/web/index.html"), "utf8");
  const nodes = Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map((match) => [match[1], new Element("div")]));

  const appended = [];
  class CaptureFormData {
    append(key, value) { appended.push([key, value && value.name ? value.name : value]); }
  }

  const context = {
    document: { getElementById: (id) => nodes[id], createElement: (tag) => new Element(tag) },
    window: { setTimeout, clearTimeout, matchMedia: () => ({ matches: true }) },
    URL: { createObjectURL: () => "blob:test-only", revokeObjectURL() {} },
    Image: class { constructor() { this.naturalWidth = 800; this.naturalHeight = 600; }
      set src(_) { queueMicrotask(() => this.onload && this.onload()); } },
    FormData: CaptureFormData,
    fetch: async (url) => (url === "/api/v1/config"
      ? { ok: true, json: async () => ({ max_files: 20, max_image_bytes: 1048576, max_total_bytes: 10485760, reconstruction_enabled: false }) }
      : { ok: true, status: 201, json: async () => ({
          object_id: "test-object",
          status: "completed",
          profile: { name: "混合素材", images: [], processing_results: [], warnings: [] },
        }) }),
    console,
    setInterval,
    clearInterval,
  };

  vm.createContext(context);
  vm.runInContext(fs.readFileSync(path.join(root, "app/web/app.js"), "utf8"), context);
  await new Promise(setImmediate);

  const photo = { name: "close.png", type: "image/png", size: 300, lastModified: 1 };
  await nodes["image-input"].listeners.change({ target: { files: [photo] } });
  assert.match(nodes["file-list"].textContent, /close\.png/, "the photo must appear in the list");

  const video = { name: "sweep.mp4", type: "video/mp4", size: 2048, lastModified: 2 };
  nodes["video-input"].listeners.change({ target: { files: [video] } });
  assert.match(nodes["file-list"].textContent, /close\.png/, "choosing a video must not clear the photos");
  assert.match(nodes["video-summary"].textContent, /sweep\.mp4/, "the video must be shown as selected");

  nodes["object-name"].value = "混合素材";
  await nodes["upload-form"].listeners.submit({ preventDefault() {} });

  const keys = appended.map(([key]) => key);
  assert.ok(keys.includes("images"), "the photo must be submitted");
  assert.ok(keys.includes("video"), "the video must be submitted");
  assert.equal(nodes["form-error"].textContent, "", "no validation error should be shown");
  console.log("video upload DOM checks passed");
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
