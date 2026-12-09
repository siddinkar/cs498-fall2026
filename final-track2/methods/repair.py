"""Turn a reconstructed mesh into closed solids so that its real volume can be filled with voxels."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SETTINGS = {'weld_decimals': 8, 'minimum_area_share': 0.01, 'uv_decimals': 4}


def weld(vertices, faces, decimals):
    """Merge coincident vertices, which the textured export duplicates along texture seams."""
    unique, inverse = np.unique(np.round(vertices, decimals), axis=0, return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    distinct = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return unique, faces[distinct]


def pieces(vertices, faces):
    """Label each face with the connected piece it belongs to, joined through shared vertices."""
    rows = np.r_[faces[:, 0], faces[:, 1]]
    cols = np.r_[faces[:, 1], faces[:, 2]]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(vertices), len(vertices)))
    _, label = connected_components(graph, directed=False)
    return label[faces[:, 0]]


def areas(vertices, faces):
    corners = vertices[faces]
    return 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)


def large_pieces(vertices, faces, share):
    """Face lists of the pieces that hold at least this share of the total surface area."""
    label, area = pieces(vertices, faces), areas(vertices, faces)
    totals = np.bincount(label, weights=area)
    return [faces[label == key] for key in np.flatnonzero(totals >= share * totals.sum())]


def compact(vertices, faces):
    used, inverse = np.unique(faces, return_inverse=True)
    return vertices[used], inverse.reshape(faces.shape)


def close_mesh(vertices, faces, cfg=SETTINGS):
    """Return vertices and faces of the same shape as closed pieces, without the small loose fragments."""
    import pymeshfix
    vertices, faces = weld(np.asarray(vertices, float), np.asarray(faces), cfg['weld_decimals'])
    out_vertices, out_faces, offset = [], [], 0
    for part in large_pieces(vertices, faces, cfg['minimum_area_share']):
        fixer = pymeshfix.MeshFix(*compact(vertices, part))
        fixer.repair(joincomp=False, remove_smallest_components=False)
        fixed_vertices, fixed_faces = np.asarray(fixer.points, float), np.asarray(fixer.faces)
        if not len(fixed_faces):
            continue
        # the repair can break one piece into several, keep every sizeable one
        for sub in large_pieces(fixed_vertices, fixed_faces, cfg['minimum_area_share']):
            sub_vertices, sub_faces = compact(fixed_vertices, sub)
            out_vertices.append(sub_vertices)
            out_faces.append(sub_faces + offset)
            offset += len(sub_vertices)
    if not out_faces:
        return vertices, faces
    return np.concatenate(out_vertices), np.concatenate(out_faces)


def closest_on_triangles(points, triangles):
    """Closest point on each triangle to its paired point, with the barycentric weights of that point."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b - a, c - a, points - a
    d1, d2 = np.einsum('ij,ij->i', ab, ap), np.einsum('ij,ij->i', ac, ap)
    d00, d01, d11 = np.einsum('ij,ij->i', ab, ab), np.einsum('ij,ij->i', ab, ac), np.einsum('ij,ij->i', ac, ac)
    denominator = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v = np.clip((d11 * d1 - d01 * d2) / denominator, 0.0, 1.0)
    w = np.clip((d00 * d2 - d01 * d1) / denominator, 0.0, 1.0)
    over = np.maximum(v + w, 1.0)
    v, w = v / over, w / over
    weights = np.stack([1.0 - v - w, v, w], axis=1)
    return np.einsum('ij,ijk->ik', weights, triangles), weights


def transfer_uv(vertices, faces, source_vertices, source_faces, source_uv, neighbours=6):
    """Texture coordinates for every corner of the new faces, read from the nearest face of the textured source."""
    from scipy.spatial import cKDTree
    source_triangles = source_vertices[source_faces]
    tree = cKDTree(source_triangles.mean(axis=1))
    centres = vertices[faces].mean(axis=1)
    _, candidates = tree.query(centres, k=min(neighbours, len(source_faces)))
    candidates = candidates.reshape(len(faces), -1)
    best, best_distance = candidates[:, 0].copy(), np.full(len(faces), np.inf)
    for column in range(candidates.shape[1]):
        nearest, _ = closest_on_triangles(centres, source_triangles[candidates[:, column]])
        distance = np.linalg.norm(nearest - centres, axis=1)
        closer = distance < best_distance
        best[closer], best_distance[closer] = candidates[closer, column], distance[closer]
    corners = vertices[faces]
    uv = np.empty((len(faces), 3, 2))
    for corner in range(3):
        _, weights = closest_on_triangles(corners[:, corner], source_triangles[best])
        uv[:, corner] = np.einsum('ij,ijk->ik', weights, source_uv[source_faces[best]])
    return uv, best_distance


def close_textured(mesh, cfg=SETTINGS):
    """Closed version of a textured mesh that keeps its texture image and material."""
    import trimesh
    source_vertices, source_faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    vertices, faces = close_mesh(source_vertices, source_faces, cfg)
    uv, _ = transfer_uv(vertices, faces, source_vertices, source_faces, np.asarray(mesh.visual.uv, float))
    # one vertex per distinct position and texture coordinate, so seams stay sharp and the rest stays shared
    corners = np.concatenate([vertices[faces].reshape(-1, 3), np.round(uv.reshape(-1, 2), cfg['uv_decimals'])], axis=1)
    unique, inverse = np.unique(corners, axis=0, return_inverse=True)
    visual = trimesh.visual.TextureVisuals(uv=unique[:, 3:], material=mesh.visual.material)
    return trimesh.Trimesh(unique[:, :3], inverse.reshape(-1, 3), visual=visual, process=False)
