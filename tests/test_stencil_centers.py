from cadinspect.stencil_centers import analyze


def region(box, area):
    x,y,u,v = box
    return {"bbox_xyxy_exclusive": box, "area_px": area, "centroid_xy": [(x+u-1)/2,(y+v-1)/2]}


def record(regions):
    area = sum(r["area_px"] for r in regions)
    boxes = [r["bbox_xyxy_exclusive"] for r in regions]
    return {"regions":regions,"area_px":area,
            "bbox_xyxy_exclusive":[min(b[0] for b in boxes),min(b[1] for b in boxes),
                                  max(b[2] for b in boxes),max(b[3] for b in boxes)],
            "centroid_xy":[sum(r["area_px"]*r["centroid_xy"][i] for r in regions)/area for i in range(2)]}


def test_distant_small_region_does_not_shift_guarded_center():
    main = region([0,0,20,20], 350)
    fragment = region([100,100,103,103], 9)
    result = analyze(record([main,fragment]), "nut", [70,8])
    assert result["strategies"]["A"] == [51.5,51.5]
    assert result["strategies"]["F"] == main["centroid_xy"]
    assert result["region_count"] == 2


def test_two_comparable_instances_abstain_and_retain_candidates():
    result = analyze(record([region([0,0,20,20], 350),region([60,60,80,80], 350)]), "nut", [70,70])
    assert result["strategies"]["F"] is None
    assert result["ambiguous"]
    assert len(result["candidates"]) == 2


def test_non_hardware_retains_union_centers_and_zero_area_is_preserved():
    result = analyze(record([region([0,0,20,20], 350)]), "enclosure", [70])
    assert set(result["strategies"]) == {"A","B"}
    assert analyze({"regions":[]}, "nut", [])["state"] == "NOT_ASSESSABLE"


def test_nearby_washer_fragments_form_one_cluster():
    result = analyze(record([region([0,0,20,20], 210),region([19,8,23,15], 15)]), "washer", [70,20])
    assert result["clusters"][0]["region_ids"] == [1,2]
    assert result["clusters"][0]["annular_box_proxy"]
    assert result["strategies"]["F"] == [11.5,10.]
