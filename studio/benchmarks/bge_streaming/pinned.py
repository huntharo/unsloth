# Only for an immutable, private, single-model benchmark.
def matches(owner, same_server, snapshot):
    return same_server and (not owner or snapshot())
