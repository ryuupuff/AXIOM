import assert from "node:assert/strict";
import { mkdir, readFile } from "node:fs/promises";
import path from "node:path";
import { after, before, test } from "node:test";

import { chromium } from "playwright-core";

const origin = process.env.AXIOM_OBSERVATORY_URL ?? "http://127.0.0.1:3000";
const executablePath = process.env.AXIOM_CHROME_PATH ?? "C:/Program Files/Google/Chrome/Application/chrome.exe";
const screenshots = process.env.AXIOM_INSPECTOR_SCREENSHOTS;
const verifiedTask = "3c9b0459";
const heuristicTask = "53b68214";
const inspector = (id) => `${origin}/inspector?task=${id}`;

let browser;
before(async () => {
  browser = await chromium.launch({ executablePath, headless: true });
  if (screenshots) await mkdir(screenshots, { recursive: true });
});
after(async () => browser?.close());

function inputBoard(page) {
  return page.getByRole("region", { name: "Input grid viewport", exact: true });
}

async function verifyNoOverflow(page) {
  const [viewport, documentWidth] = await page.evaluate(() => [window.innerWidth, document.documentElement.scrollWidth]);
  assert.equal(documentWidth, viewport);
}

async function api(relative) {
  const response = await fetch(`${origin}/api/v1/tasks/${relative}`);
  assert.equal(response.status, 200);
  return response.json();
}

async function assertGeometry(board, scene, objectId) {
  const raster = await board.getByRole("img").boundingBox();
  const selected = await board.locator(`[data-overlay="bbox"][data-object-id="${objectId}"]`).boundingBox();
  const [top, left, bottom, right] = scene.objects[objectId].bbox;
  const [rows, cols] = scene.shape;
  assert(Math.abs(raster.width / cols - raster.height / rows) < 0.08, "cells remain square");
  const target = [raster.x + raster.width * left / cols, raster.y + raster.height * top / rows,
    raster.width * (right - left) / cols, raster.height * (bottom - top) / rows];
  for (const [index, value] of [selected.x, selected.y, selected.width, selected.height].entries()) {
    assert(Math.abs(value - target[index]) < 0.2, "bounds stay aligned to cells");
  }
  return raster;
}

function delayedResponse(page, matches) {
  let unblock;
  let acknowledge;
  const gate = new Promise((resolve) => { unblock = resolve; });
  const arrived = new Promise((resolve) => { acknowledge = resolve; });
  const route = page.route(matches, async (request) => {
    const response = await request.fetch();
    acknowledge();
    await gate;
    // A change of scene can abort the pending request before it is released.
    await request.fulfill({ response }).catch(() => {});
  }, { times: 1 });
  return { arrived, route, release: unblock };
}

test("Inspector overlays, navigation and scene export at desktop, tablet and phone widths", { timeout: 45_000 }, async () => {
  const scene = await api(`${verifiedTask}/scenes/demo-input/0`);
  for (const width of [1440, 768, 375]) {
    const page = await browser.newPage({ viewport: { width, height: 880 }, acceptDownloads: true });
    const errors = [];
    page.on("pageerror", (error) => errors.push(String(error)));
    try {
      if (width === 1440) {
        await page.goto(`${origin}/explorer?task=${verifiedTask}`);
        await page.getByRole("link", { name: "Inspect puzzle" }).click();
        await page.waitForURL((url) => url.pathname === "/inspector" && url.searchParams.get("task") === verifiedTask);
      } else {
        await page.goto(inspector(verifiedTask));
      }
      const board = inputBoard(page);
      await board.locator('[data-overlay="bbox"]').first().waitFor();
      const raster = await assertGeometry(board, scene, 0);
      const [row, column] = scene.objects[0].cells[0];
      await page.mouse.click(
        raster.x + raster.width * (column + 0.5) / scene.shape[1],
        raster.y + raster.height * (row + 0.5) / scene.shape[0],
      );
      await page.getByText("single cell", { exact: true }).waitFor();
      assert.equal(await page.getByRole("combobox", { name: "Object", exact: true }).inputValue(), "0");
      await page.getByRole("checkbox", { name: "Masks" }).check();
      await page.getByRole("checkbox", { name: "Centroids" }).check();
      assert.equal(await board.locator('[data-overlay="mask"]').count(), scene.objects.flatMap((item) => item.cells).length);
      assert.equal(await board.locator('[data-overlay="centroid"]').count(), scene.objects.length);
      await page.getByRole("button", { name: "Zoom in", exact: true }).click();
      const zoomed = await assertGeometry(board, scene, 0);
      assert(Math.abs(zoomed.width / raster.width - 1.5) < 0.03);
      await page.getByRole("button", { name: "Reset zoom to fit" }).click();
      await page.getByRole("button", { name: "Relationships", exact: true }).click();
      await page.getByText("Minimum cell distance", { exact: true }).waitFor();
      await board.locator('[data-highlight="related"]').waitFor();
      await page.getByRole("button", { name: "Matches", exact: true }).click();
      await page.getByText("Verified", { exact: true }).waitFor();
      const partner = page.getByRole("region", { name: "Output grid viewport", exact: true })
        .locator('[data-highlight="verified"]');
      const first = await partner.getAttribute("data-object-id");
      await page.getByRole("button", { name: "Next candidate", exact: true }).click();
      await page.getByText("Candidate 2 of 4", { exact: true }).waitFor();
      assert.notEqual(await partner.getAttribute("data-object-id"), first);
      await page.getByRole("button", { name: "Next transform", exact: true }).click();
      await page.getByText("Transform 2 of 8", { exact: true }).waitFor();
      await verifyNoOverflow(page);
      if (screenshots) await page.screenshot({ path: path.join(screenshots, `inspector-${width}.png`), fullPage: true });
      const [download] = await Promise.all([
        page.waitForEvent("download"),
        page.getByRole("link", { name: "Export scene JSON" }).click(),
      ]);
      const exported = JSON.parse(await readFile(await download.path(), "utf8"));
      assert.equal(exported.schema_version, 1);
      assert.equal(exported.inspection.task_id, verifiedTask);
      assert.equal(exported.inspection.role, "demo-input");
      assert.equal(exported.objects.length, scene.objects.length);
      assert.deepEqual(errors, []);
    } finally {
      await page.close();
    }
  }
});

test("Delayed responses cannot cross settings or task changes", { timeout: 35_000 }, async () => {
  const page = await browser.newPage();
  try {
    await page.goto(inspector(verifiedTask));
    await inputBoard(page).locator('[data-overlay="bbox"]').first().waitFor();
    const properties = delayedResponse(page, (url) => url.pathname.endsWith("/demo-input/0/objects/0"));
    await properties.route;
    try {
      await page.getByRole("combobox", { name: "Object", exact: true }).selectOption("0");
      await properties.arrived;
      await page.getByText("Loading object properties…").waitFor();
      await page.getByRole("combobox", { name: "Connectivity" }).selectOption("8");
      await inputBoard(page).locator('[data-overlay="bbox"]').first().waitFor();
      assert.equal(await page.getByRole("combobox", { name: "Object", exact: true }).inputValue(), "");
    } finally {
      properties.release();
    }
    await page.getByText("Select an occupied cell or choose an object to inspect.").waitFor();
    assert.equal(await page.getByText("Colour counts", { exact: true }).count(), 0);

    const oldScene = delayedResponse(page, (url) => url.pathname.endsWith(
      `/${verifiedTask}/scenes/demo-input/0`) && url.searchParams.get("grouping") === "foreground");
    await oldScene.route;
    try {
      await page.getByRole("combobox", { name: "Grouping", exact: true }).selectOption("foreground");
      await oldScene.arrived;
      await page.evaluate((id) => window.history.pushState(null, "", `/inspector?task=${id}`), heuristicTask);
      await page.getByRole("link", { name: heuristicTask, exact: true }).waitFor();
      await inputBoard(page).locator('[data-overlay="bbox"]').first().waitFor();
    } finally {
      oldScene.release();
    }
    await page.getByRole("combobox", { name: "Object", exact: true }).selectOption("0");
    await page.getByRole("button", { name: "Matches", exact: true }).click();
    await page.getByText("Heuristic", { exact: true }).waitFor();
    await page.getByRole("region", { name: "Output grid viewport", exact: true })
      .locator('[data-highlight="heuristic"]').waitFor();
    await page.getByRole("combobox", { name: "Grid entry", exact: true }).selectOption("test:1");
    await page.getByRole("region", { name: "Test input grid viewport", exact: true })
      .locator('[data-overlay="bbox"]').first().waitFor();
    assert.equal(await page.getByRole("button", { name: "Matches", exact: true }).count(), 0);
    assert.equal(await page.getByRole("region", { name: "Output grid viewport", exact: true }).count(), 0);
  } finally {
    await page.close();
  }
});
