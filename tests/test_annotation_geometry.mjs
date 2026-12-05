import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {test} from "node:test";

// Use the browser module unchanged and avoid a Node package manifest.
const source = await readFile(new URL("../tools/annotation/geometry.js", import.meta.url), "utf8");
const {BOX, CENTER, blank, boxFromDrag, contains, displayPoint, importRows, nativePoint,
    validBox, validate, zoomAt} = await import("data:text/javascript;base64," + Buffer.from(source).toString("base64"));

const info = {component_id: "sample--001", image_size_wh: [100, 80]};
const index = new Map([[info.component_id, info]]);

test("round trip across zoom, pan and viewport sizes", () => {
    for (const scale of [.125, .5, 1, 2, 8]) {
        for (const [x, y] of [[0, 0], [-260, 174], [350, 120]]) {
            const view = {x, y, scale};
            const point = [43.5, 67.5];
            const displayed = displayPoint(point, view);
            assert.deepEqual(nativePoint(displayed, view), point);
            assert.ok(nativePoint(displayed, zoomAt(displayed, scale * 1.7, view))
                .every((value, i) => Math.abs(value - point[i]) < 1e-9));
        }
    }
});

test("native bounds, reverse drag and exclusive maxima", () => {
    assert.ok(contains([0, 0], info.image_size_wh));
    assert.ok(!contains([100, 79], info.image_size_wh));
    assert.ok(!contains([0, -1], info.image_size_wh));
    assert.deepEqual(boxFromDrag([99.5, 79.5], [-2, 2.5], info.image_size_wh), [0, 2, 100, 80]);
    assert.ok(validBox([0, 0, 100, 80], info.image_size_wh));
    assert.ok(!validBox([0, 0, 101, 80], info.image_size_wh));
    assert.ok(!validBox([1, 0, 1, 80], info.image_size_wh));
});

test("JSON round trip preserves labels and admits independently verified coordinates", () => {
    const prior = {...blank(info), status: "PRESENT", reviewer: "Human"};
    const existing = new Map([[info.component_id, prior]]);
    const verified = {...prior, [CENTER]: [15, 30], [BOX]: [11, 25, 20, 37],
        verification_source: "Original photo", localization_verified: true};
    const document = JSON.parse(JSON.stringify({entries: [verified]}));
    assert.deepEqual(importRows(document, index, existing, existing).updates.get(info.component_id), verified);
    const conflict = {entries: [{...prior, status: "ABSENT"}]};
    assert.equal(importRows(conflict, index, existing, existing).conflicts, 1);
    assert.equal(existing.get(info.component_id).status, "PRESENT");
    assert.throws(() => importRows({entries: [prior, prior]}, index, existing, existing), /Duplicate/);
    assert.throws(() => importRows({entries: [{...prior, component_id: "other"}]}, index, existing, existing), /Unknown/);
});

test("uncertain rows may have null coordinates, and verification requires provenance", () => {
    const row = {...blank(info), status: "UNCERTAIN", reviewer: "Human"};
    validate(row, index);
    assert.throws(() => validate({...row, reviewer: null}, index), /reviewer/);
    assert.throws(() => validate({...row, [CENTER]: [100, 1]}, index), /outside/);
    assert.throws(() => validate({...row, localization_verified: true}, index), /Verification/);
    assert.throws(() => validate({...row, status: "OTHER"}, index), /status/);
    assert.throws(() => validate({...row, image_size_wh: [100, 81]}, index), /dimensions/);
});
