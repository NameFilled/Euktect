"""Streaming FASTA parser with unique record identifiers."""


def fasta_records(path):
    identifier = None
    sequence = bytearray()
    seen = set()
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith(b">"):
                if identifier is not None:
                    if not sequence:
                        raise ValueError(f"Empty FASTA record: {identifier}")
                    yield identifier, bytes(sequence)
                fields = line[1:].split()
                if not fields or fields[0] in seen:
                    raise ValueError(f"Missing or duplicate FASTA identifier at line {number}")
                identifier = fields[0].decode("utf-8")
                seen.add(fields[0])
                sequence.clear()
            else:
                if identifier is None or len(line.split()) != 1:
                    raise ValueError(f"Invalid FASTA sequence line {number}")
                sequence.extend(line.upper())
    if identifier is None or not sequence:
        raise ValueError("Empty FASTA file or terminal record")
    yield identifier, bytes(sequence)
