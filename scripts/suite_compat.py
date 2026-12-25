"""Read frozen pre-rename runs without rewriting their recorded source hashes."""

# Exact before/after digests for the import rename and these two readers.
# No exceptions for changes to data, parameters, scores or other source versions.
_RENAME = {
    "mac_codec": (
        "99cd237b8a4b29c90fa50f04fe98df097b11975ca1c194ae284ef2da11634874",
        "7bc0c7775afb7c1b435581be5f5def55b25c10a852d3a780ff29ab1dc5cef1b0",
    ),
    "suite_train": (
        "dc262c714a84e755270bd548db0827a9e7c0539fff041685243d19b78f649b44",
        "9aa5ef5a68e8807ee4536dbf24c4110dd9e879a1d0a6ed6bc8c7c2360f9cd826",
    ),
    "suite_forecast": (
        "663da2c545e8586b911778fd662fc7ff34e5f67ce3b4d3b64ac5e5108cacc10b",
        "a97ab1cd652694ef51112f76599f8955379d0581d5dcf37f21c2aec7e051c483",
    ),
}


def matches_record(saved, current):
    if saved == current:
        return True
    if "code" in saved:
        code = dict(saved["code"])
        for name in ("mac_codec", "suite_train"):
            old, new = _RENAME[name]
            if code.get(name) != old:
                return False
            code[name] = new
        return {**saved, "code": code} == current
    old, new = _RENAME["suite_forecast"]
    return (
        saved.get("script_sha256") == old and {**saved, "script_sha256": new} == current
    )
