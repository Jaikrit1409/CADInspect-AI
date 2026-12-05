export const CENTER = "observed_mounting_site_center_xy";
export const BOX = "observed_component_bbox_xyxy_exclusive";
export const statuses = ["PRESENT", "ABSENT", "UNCERTAIN", "NOT_ASSESSABLE"];
export const textFields = ["visible_evidence", "identity_uncertainty", "occlusion", "reviewer", "verification_source", "annotation_notes"];

export function nativePoint(point, view) {
    return [(point[0] - view.x) / view.scale, (point[1] - view.y) / view.scale];
}

export function displayPoint(point, view) {
    return [view.x + point[0] * view.scale, view.y + point[1] * view.scale];
}

export function zoomAt(point, scale, view) {
    const [x, y] = nativePoint(point, view);
    return {x: point[0] - x * scale, y: point[1] - y * scale, scale};
}

export function contains(point, [width, height]) {
    return Array.isArray(point) && point.length === 2 && point.every(Number.isFinite)
        && point[0] >= 0 && point[1] >= 0 && point[0] < width && point[1] < height;
}

export function boxFromDrag(start, end, [width, height]) {
    return [
        Math.max(0, Math.floor(Math.min(start[0], end[0]))),
        Math.max(0, Math.floor(Math.min(start[1], end[1]))),
        Math.min(width, Math.ceil(Math.max(start[0], end[0]))),
        Math.min(height, Math.ceil(Math.max(start[1], end[1]))),
    ];
}

export function validBox(box, [width, height]) {
    return Array.isArray(box) && box.length === 4 && box.every(Number.isInteger)
        && box[0] >= 0 && box[1] >= 0 && box[2] <= width && box[3] <= height
        && box[0] < box[2] && box[1] < box[3];
}

export function blank(caseInfo) {
    return {
        component_id: caseInfo.component_id, image_size_wh: caseInfo.image_size_wh,
        status: null, [CENTER]: null, [BOX]: null, localization_verified: false,
        ...Object.fromEntries(textFields.map(field => [field, null])),
    };
}

export function validate(row, cases) {
    const info = cases.get(row.component_id);
    if (!info) throw new Error("Unknown component ID: " + row.component_id);
    const size = info.image_size_wh;
    if (!Array.isArray(row.image_size_wh) || row.image_size_wh.length !== 2
        || !size.every((v, i) => v === row.image_size_wh[i])) throw new Error("Photograph dimensions differ.");
    if (row.status !== null && !statuses.includes(row.status)) throw new Error("Invalid status.");
    if (textFields.some(key => row[key] !== null && typeof row[key] !== "string")) throw new Error("Invalid annotation text.");
    if (row.status && !row.reviewer?.trim()) throw new Error("Enter a reviewer for each classified case.");
    if (typeof row.localization_verified !== "boolean") throw new Error("Invalid verification flag.");
    if (row[CENTER] !== null && !contains(row[CENTER], size)) throw new Error("Mounting center is outside the photograph.");
    if (row[BOX] !== null && (!validBox(row[BOX], size) || row.status !== "PRESENT")) throw new Error("A box requires PRESENT and valid bounds.");
    if (row.localization_verified && (!row[CENTER] && !row[BOX] || !row.status || !row.reviewer?.trim() || !row.verification_source?.trim()))
        throw new Error("Verification requires coordinates, a status, reviewer and verification source.");
}

export function importRows(document, cases, existing, protectedRows) {
    if (!Array.isArray(document.entries)) throw new Error("Expected an entries array.");
    const updates = new Map();
    const seen = new Set();
    let conflicts = 0;
    for (const source of document.entries) {
        if (!source || typeof source !== "object") throw new Error("Invalid row.");
        const id = source.component_id;
        if (seen.has(id)) throw new Error("Duplicate annotation: " + id);
        seen.add(id);
        if (!cases.has(id)) throw new Error("Unknown component ID: " + id);
        // Legacy reviewed exports predate dimensions and did not verify coordinates.
        const defaults = blank(cases.get(id));
        const row = {...defaults};
        for (const key of Object.keys(defaults)) {
            if (Object.hasOwn(source, key)) row[key] = source[key];
        }
        validate(row, cases);
        const current = existing.get(id);
        const protectedRow = protectedRows.get(id);
        const editableKeys = Object.keys(defaults).filter(key => key !== "image_size_wh");
        const fillsOnly = editableKeys.every(key =>
            current[key] === defaults[key] || JSON.stringify(current[key]) === JSON.stringify(row[key])
            || row[key] === defaults[key]);
        if (!fillsOnly || (protectedRow && row.status && row.status !== protectedRow.status)) {
            conflicts++;
            continue;
        }
        const merged = {...current};
        for (const key of editableKeys) if (row[key] !== defaults[key]) merged[key] = row[key];
        validate(merged, cases);
        updates.set(id, merged);
    }
    return {updates, conflicts};
}
