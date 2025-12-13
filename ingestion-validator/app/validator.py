from jsonschema import Draft7Validator


def split_valid_invalid(batch, schema_dict):
    v = Draft7Validator(schema_dict)
    valids, invalids = [], []
    for idx, rec in enumerate(batch, start=1):
        errors = []
        for err in v.iter_errors(rec):
            path = ".".join(str(p) for p in err.path)
            errors.append(
                {
                    "code": err.validator or "validation_error",
                    "field": path,
                    "reason": err.message,
                }
            )
        if errors:
            invalids.append(
                {
                    "record": rec,
                    "errors": errors,
                    "line": idx,
                }
            )
        else:
            valids.append(rec)
    return valids, invalids
