from jsonschema import Draft7Validator

def split_valid_invalid(batch, schema_dict):
    v = Draft7Validator(schema_dict)
    valids, invalids = [], []
    for rec in batch:
        errs = list(v.iter_errors(rec))
        if errs:
            invalids.append({
                "record": rec,
                "errors": [e.message for e in errs]
            })
        else:
            valids.append(rec)
    return valids, invalids
