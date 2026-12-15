# The graph store, Neo4j Community (package 1.3a): one place for its name, image, port and
# files, shared by scripts/neo4j-up.sh, neo4j-down.sh, check-neo4j-offline.sh and
# save-neo4j-image.sh. Sourced, not run; $repo must be set.

# The project prefix first: the Supabase scripts select containers whose name ends in
# _hugin_poc or that carry the CLI's label, and this one has neither.
NEO4J_CONTAINER=hugin_poc_neo4j
# Every Neo4j script acts on a container only if it carries this label as well as the name.
NEO4J_LABEL=org.hugin-munin.store=neo4j

# 5.26 LTS Community, pinned (user decision 2026-10-26). The index digest is what was
# pulled; the amd64 manifest is the one it resolved to on devbox. The image id (the digest
# of its config) is the local pin: it survives docker save and docker load, the registry
# digests do not, so the scripts run the image by id.
NEO4J_VERSION=5.26.32
NEO4J_IMAGE_TAG="neo4j:$NEO4J_VERSION-community"
NEO4J_IMAGE_DIGEST=sha256:adaa077a3ab023015143b8f73f7076a7d053f12985f5b06f4c6a128c3a2f7240
NEO4J_IMAGE_AMD64=sha256:3ce16479a48a16cc061530ef6a42111ea3ae8dcad1d2671ce4cd243d403138a7
NEO4J_IMAGE_ID=sha256:c8b0c442afcb1688cb26e585938842b84a882a164d9260506d21b4774e20c260
# The offline set's copy (scripts/save-neo4j-image.sh); its SHA-256 is in the .sha256 file.
NEO4J_IMAGE_TAR="$repo/vendor/images/neo4j-$NEO4J_VERSION-community.tar"

# Bolt, published on 127.0.0.1 only; 54631 stays reserved for HTTP, which is off.
NEO4J_PORT=54630
NEO4J_BOLT=7687

# Data, logs and the auth file: bind mounts, sensitive storage (persistence.md).
NEO4J_STATE="$repo/var/neo4j"
NEO4J_SETTINGS="$repo/deploy/devbox/neo4j.env"
