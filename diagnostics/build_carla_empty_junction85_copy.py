#!/usr/bin/env python3
"""Build a separate diagnostic copy for one verified NuRec OpenDRIVE map.

Remove only empty junction 85 and road 8's predecessor reference to it. All
other XML bytes and the input JSON files are preserved. This is a controlled
compatibility experiment; success must be checked on the CARLA server.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import xml.etree.ElementTree as ET


SOURCE_SHA256 = "60b23b689559208116d2f47e0b7069dba6e2b3854423cf64d854f3017328e518"
EMPTY_JUNCTION = b'<junction id="85" name="">\n</junction>\n'
PREDECESSOR = b'<predecessor elementType="junction" elementId="85"/>\n'


def digest(content):
    return hashlib.sha256(content).hexdigest()


def tree_signature(element):
    return (element.tag, tuple(sorted(element.attrib.items())),
            (element.text or "").strip(), tuple(tree_signature(child) for child in element))


def prepare(source, target, archive):
    original = (source / "map.xodr").read_bytes()
    if digest(original) != SOURCE_SHA256:
        raise ValueError("Source map hash differs from the reviewed map; no copy created.")
    root = ET.fromstring(original)
    roads = root.findall("road")
    junctions = root.findall("junction")
    empty = [j for j in junctions if j.get("id") == "85"]
    if len(roads) != 82 or len(junctions) != 9 or len(empty) != 1 or len(empty[0]):
        raise ValueError("Expected 82 roads, 9 junctions and child-free junction 85.")
    references = [(road, node) for road in roads for node in road.findall("link/*")
                  if node.get("elementType") == "junction" and node.get("elementId") == "85"]
    if len(references) != 1 or references[0][0].get("id") != "8" or references[0][1].tag != "predecessor":
        raise ValueError("Junction 85 references differ from the reviewed map.")
    if any(road.get("junction") == "85" for road in roads):
        raise ValueError("A road belongs to junction 85; no change made.")
    if original.count(EMPTY_JUNCTION) != 1 or original.count(PREDECESSOR) != 1:
        raise ValueError("Expected byte ranges are not unique.")
    modified = original.replace(EMPTY_JUNCTION, b"").replace(PREDECESSOR, b"")
    patched = ET.fromstring(modified)

    # Compare the entire parsed map against precisely the two intended removals.
    expected = copy.deepcopy(root)
    expected.remove(next(j for j in expected.findall("junction") if j.get("id") == "85"))
    expected_road = next(r for r in expected.findall("road") if r.get("id") == "8")
    expected_road.find("link").remove(expected_road.find("link/predecessor"))
    if tree_signature(expected) != tree_signature(patched):
        raise ValueError("Unexpected semantic XML change.")
    geometry_tags = ("planView", "elevationProfile", "lateralProfile", "lanes", "objects", "signals")
    patched_roads = {road.get("id"): road for road in patched.findall("road")}
    if len(patched_roads) != 82 or len(patched.findall("junction")) != 8:
        raise ValueError("Unexpected output counts.")
    for road in roads:
        other = patched_roads[road.get("id")]
        if road.attrib != other.attrib:
            raise ValueError("Road attributes changed.")
        for tag in geometry_tags:
            before, after = road.find(tag), other.find(tag)
            if (None if before is None else ET.tostring(before)) != (None if after is None else ET.tostring(after)):
                raise ValueError("Road geometry, lanes or objects changed.")
    json_files = list(source.glob("*.json"))
    if target.exists() or archive.exists():
        raise FileExistsError("Target directory or archive already exists; choose new output paths.")
    target.mkdir(parents=True)
    (target / "map.xodr").write_bytes(modified)
    copied = {}
    for path in json_files:
        destination = target / path.name
        shutil.copy2(path, destination)
        content = path.read_bytes()
        if destination.read_bytes() != content:
            raise ValueError("JSON copy differs from source.")
        copied[path.name] = digest(content)
    report = {
        "purpose": "Controlled diagnostic copy for the CARLA 0.9.16 empty-junction mesh path",
        "source_sha256": digest(original), "derived_sha256": digest(modified),
        "changes": ["Removed child-free junction 85", "Removed road 8 predecessor reference to junction 85"],
        "road_count_before": 82, "road_count_after": 82,
        "junction_count_before": 9, "junction_count_after": 8,
        "road_geometry_lanes_objects_unchanged": True,
        "all_other_xml_bytes_preserved": True,
        "copied_json_sha256": copied,
        "runtime_status": "Not yet tested on the real CARLA server",
        "scientific_note": "Keep the original data and record this boundary-connectivity adaptation in subsequent experiments.",
        "source_code": "https://github.com/carla-simulator/carla/blob/0.9.16/LibCarla/source/carla/road/Map.cpp#L1123-L1177",
    }
    (target / "map_compatibility_fix.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if (source / "map.xodr").read_bytes() != original:
        raise ValueError("Source map changed during processing.")
    with tarfile.open(archive, "w:gz") as package:
        package.add(target, arcname=target.name)
    print(json.dumps({"target": str(target), "archive": str(archive), **report}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.target.resolve(), args.archive.resolve())


if __name__ == "__main__":
    main()
