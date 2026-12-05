import {CENTER, BOX, textFields, nativePoint, displayPoint, zoomAt, contains, boxFromDrag,
    validBox, blank, validate, importRows} from "./geometry.js";

const el = id => document.getElementById(id);
const canvas = el("photo");
const context = canvas.getContext("2d");
const histories = new Map();
const fields = ["status", ...textFields, "localization_verified"];
let cases, records, initial, protectedRows;
let selected, photo, gesture, preview, view, viewport;
let imageRequest = 0;

async function read(name) {
    const response = await fetch(name);
    if (!response.ok) throw new Error("Cannot read " + name);
    return response.json();
}

function message(content) {
    el("message").textContent = content;
}

function draw() {
    const ratio = window.devicePixelRatio || 1;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, viewport[0], viewport[1]);
    if (!photo) return;
    context.imageSmoothingEnabled = view.scale < 1;
    context.drawImage(photo, view.x, view.y, photo.naturalWidth * view.scale, photo.naturalHeight * view.scale);
    const row = records.get(selected.component_id);
    function outline(box, color, dashed) {
        if (!box) return;
        const [x, y] = displayPoint(box, view);
        context.strokeStyle = color;
        context.setLineDash(dashed ? [7, 4] : []);
        context.strokeRect(x, y, (box[2] - box[0]) * view.scale, (box[3] - box[1]) * view.scale);
    }
    if (el("projection").checked) outline(selected.projected_bbox, "#4df4ff", true);
    outline(preview || row[BOX], "#ffac5b", false);
    if (row[CENTER]) {
        const [x, y] = displayPoint(row[CENTER].map(v => v + .5), view);
        context.setLineDash([]);
        context.strokeStyle = "#ffac5b";
        context.beginPath();
        context.moveTo(x - 8, y); context.lineTo(x + 8, y);
        context.moveTo(x, y - 8); context.lineTo(x, y + 8);
        context.stroke();
    }
}

function setScale(scale, anchor = viewport.map(v => v / 2)) {
    view = zoomAt(anchor, Math.max(.025, Math.min(24, scale)), view);
    draw();
}

function fit() {
    if (!photo) return;
    const [width, height] = selected.image_size_wh;
    const scale = Math.min(viewport[0] / width, viewport[1] / height, 1);
    view = {x: (viewport[0] - width * scale) / 2, y: (viewport[1] - height * scale) / 2, scale};
    draw();
}

function resize() {
    const previous = viewport;
    viewport = [canvas.clientWidth, canvas.clientHeight];
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(viewport[0] * ratio);
    canvas.height = Math.round(viewport[1] * ratio);
    if (view && previous) {
        view.x += (viewport[0] - previous[0]) / 2;
        view.y += (viewport[1] - previous[1]) / 2;
    }
    draw();
}

function renderForm() {
    const row = records.get(selected.component_id);
    for (const key of fields) {
        if (key === "localization_verified") el(key).checked = row[key];
        else el(key).value = row[key] ?? "";
    }
    el("status").disabled = protectedRows.has(selected.component_id);
    el("coordinates").textContent = "Center: " + (row[CENTER]?.join(", ") ?? "—")
        + " | Box: " + (row[BOX]?.join(", ") ?? "—");
    draw();
}

function edit(patch) {
    const id = selected.component_id;
    histories.get(id).push(records.get(id));
    records.set(id, {...records.get(id), ...patch});
    renderForm();
}

async function showCase() {
    const id = el("case").value;
    selected = cases.get(id);
    const size = selected.image_size_wh;
    el("description").textContent = selected.name + " · " + size.join(" × ")
        + " px" + (selected.reason ? " · " + selected.reason : "");
    el("projection").checked = false;
    el("projection").disabled = !selected.projected_bbox;
    el("cad").src = selected.cad;
    el("stencil").src = selected.stencil;
    photo = view = gesture = preview = null;
    message("");
    renderForm();
    const request = ++imageRequest;
    const image = new Image();
    image.src = selected.photo;
    try {
        await image.decode();
        if (request !== imageRequest) return;
        if (image.naturalWidth !== size[0] || image.naturalHeight !== size[1]) throw new Error("Photograph dimensions differ from index.");
        photo = image;
        fit();
    } catch (error) {
        if (request === imageRequest) message(error.message);
    }
}

const pointer = event => {
    const rect = canvas.getBoundingClientRect();
    return [(event.clientX - rect.left) * viewport[0] / rect.width,
        (event.clientY - rect.top) * viewport[1] / rect.height];
};

canvas.addEventListener("wheel", event => {
    if (!photo) return;
    event.preventDefault();
    setScale(view.scale * Math.exp(-Math.sign(event.deltaY) * .21), pointer(event));
}, {passive: false});

canvas.addEventListener("pointerdown", event => {
    if (!photo || gesture || event.button !== 0) return;
    const point = pointer(event);
    const native = nativePoint(point, view);
    const tool = el("tool").value;
    if (tool !== "pan" && !contains(native, selected.image_size_wh)) return;
    if (tool === "box" && records.get(selected.component_id).status !== "PRESENT") {
        message("Select PRESENT before drawing an observed component box.");
        return;
    }
    gesture = {id: event.pointerId, tool, point, native, x: view.x, y: view.y};
    canvas.setPointerCapture(event.pointerId);
});

canvas.addEventListener("pointermove", event => {
    if (!photo) return;
    const point = pointer(event);
    const native = nativePoint(point, view);
    el("position").textContent = contains(native, selected.image_size_wh)
        ? "Original pixel " + native.map(Math.floor).join(", ") + " · " + Math.round(100 * view.scale) + "%" : "";
    if (gesture?.id !== event.pointerId) return;
    if (gesture.tool === "pan") {
        view.x = gesture.x + point[0] - gesture.point[0];
        view.y = gesture.y + point[1] - gesture.point[1];
    } else if (gesture.tool === "box") {
        preview = boxFromDrag(gesture.native, native, selected.image_size_wh);
    }
    draw();
});

canvas.addEventListener("pointerup", event => {
    if (gesture?.id !== event.pointerId) return;
    const {tool, native, point: start} = gesture;
    gesture = preview = null;
    const end = pointer(event);
    const nativeEnd = nativePoint(end, view);
    if (tool === "center" && contains(nativeEnd, selected.image_size_wh)) {
        edit({[CENTER]: nativeEnd.map(Math.floor), localization_verified: false});
    }
    if (tool === "box" && Math.hypot(end[0] - start[0], end[1] - start[1]) >= 3) {
        const box = boxFromDrag(native, nativeEnd, selected.image_size_wh);
        if (validBox(box, selected.image_size_wh)) edit({[BOX]: box, localization_verified: false});
    }
    draw();
});

canvas.addEventListener("pointercancel", () => { gesture = preview = null; draw(); });
el("fit").onclick = fit;
el("native").onclick = () => { if (photo) setScale(1); };
el("zoomIn").onclick = () => { if (photo) setScale(view.scale * 1.5); };
el("zoomOut").onclick = () => { if (photo) setScale(view.scale / 1.5); };
el("projection").onchange = draw;
el("case").onchange = showCase;

for (const key of fields) {
    el(key).onchange = () => {
        const field = el(key);
        const value = field.type === "checkbox" ? field.checked : field.value.trim() || null;
        const patch = {[key]: value};
        if (key === "status" && value !== "PRESENT") patch[BOX] = null;
        if (["status", "reviewer", "verification_source"].includes(key)) patch.localization_verified = false;
        edit(patch);
    };
}

el("undo").onclick = () => {
    const id = selected.component_id;
    const prior = histories.get(id).pop();
    if (prior) records.set(id, prior);
    renderForm();
};
el("reset").onclick = () => {
    if (confirm("Reset this case to its imported or initial values?")) edit(initial.get(selected.component_id));
};
el("import").onchange = async event => {
    const file = event.target.files[0];
    if (!file) return;
    try {
        const {updates, conflicts} = importRows(JSON.parse(await file.text()), cases, records, protectedRows);
        for (const [id, row] of updates) {
            histories.get(id).push(records.get(id));
            records.set(id, row);
            initial.set(id, row);
        }
        renderForm();
        message("Imported " + updates.size + " rows. Preserved " + conflicts + " conflicting existing rows.");
    } catch (error) {
        message(error.message);
    } finally {
        event.target.value = "";
    }
};
el("export").onclick = () => {
    try {
        for (const row of records.values()) {
            try { validate(row, cases); } catch (error) { throw new Error(row.component_id + ": " + error.message); }
        }
        const blob = new Blob([JSON.stringify({schema_version: 1, entries: [...records.values()]}, null, 2)], {type: "application/json"});
        const link = document.createElement("a");
        link.href = URL.createObjectURL(blob);
        link.download = "mounting_site_annotations.json";
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 1000);
        message("Exported. Keep the JSON before closing this tab.");
    } catch (error) { message(error.message); }
};

async function start() {
    const [index, reviewed] = await Promise.all([read("review_index.json"), read("reviewed_annotations.json")]);
    cases = new Map(index.entries.map(row => [row.component_id, row]));
    protectedRows = new Map(reviewed.entries.map(row => [row.component_id, row]));
    initial = new Map(index.entries.map(row => [row.component_id, protectedRows.get(row.component_id) || blank(row)]));
    records = new Map(initial);
    for (const [group, title] of [["reviewed", "Reviewed development"], ["pilot", "Unreviewed pilot"], ["comparison", "Unverified comparison"]]) {
        const options = document.createElement("optgroup");
        options.label = title;
        for (const row of index.entries.filter(row => row.group === group)) {
            options.append(new Option(row.component_id + " · " + row.name, row.component_id));
            histories.set(row.component_id, []);
        }
        el("case").append(options);
    }
    resize();
    new ResizeObserver(resize).observe(canvas);
    await showCase();
}

start().catch(error => message(error.message));
