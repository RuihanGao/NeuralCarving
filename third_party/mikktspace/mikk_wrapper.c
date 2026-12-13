/* Thin C wrapper exposing the official MikkTSpace generator over flat
 * face-corner arrays, so numpy can drive it through ctypes.
 *
 * Vendored spec: _docs/code-review/tier1_fix_normal_frames_mikktspace.md §3.
 * Input arrays are triangle-corner-expanded (F*3 corners), NOT indexed.
 */
#include "mikktspace.h"
#include <string.h>


typedef struct {
    int n_faces;

    /* positions: F * 3 corners * 3 floats
     * normals:   F * 3 corners * 3 floats
     * uvs:       F * 3 corners * 2 floats
     * out:       F * 3 corners * 4 floats (tangent xyz + handedness w) */
    const float *positions;
    const float *normals;
    const float *uvs;

    float *out;
} MeshData;


static int get_num_faces(const SMikkTSpaceContext *ctx)
{
    MeshData *m = (MeshData *)ctx->m_pUserData;
    return m->n_faces;
}


static int get_num_vertices_of_face(const SMikkTSpaceContext *ctx, const int face)
{
    (void)ctx;
    (void)face;
    return 3;  /* triangulated input only */
}


static void get_position(const SMikkTSpaceContext *ctx, float out[],
                         const int face, const int vert)
{
    MeshData *m = (MeshData *)ctx->m_pUserData;
    const int i = face * 3 + vert;
    out[0] = m->positions[3 * i + 0];
    out[1] = m->positions[3 * i + 1];
    out[2] = m->positions[3 * i + 2];
}


static void get_normal(const SMikkTSpaceContext *ctx, float out[],
                       const int face, const int vert)
{
    MeshData *m = (MeshData *)ctx->m_pUserData;
    const int i = face * 3 + vert;
    out[0] = m->normals[3 * i + 0];
    out[1] = m->normals[3 * i + 1];
    out[2] = m->normals[3 * i + 2];
}


static void get_texcoord(const SMikkTSpaceContext *ctx, float out[],
                         const int face, const int vert)
{
    MeshData *m = (MeshData *)ctx->m_pUserData;
    const int i = face * 3 + vert;
    out[0] = m->uvs[2 * i + 0];
    out[1] = m->uvs[2 * i + 1];
}


static void set_tangent(const SMikkTSpaceContext *ctx, const float tangent[],
                        const float sign, const int face, const int vert)
{
    MeshData *m = (MeshData *)ctx->m_pUserData;
    const int i = face * 3 + vert;
    m->out[4 * i + 0] = tangent[0];
    m->out[4 * i + 1] = tangent[1];
    m->out[4 * i + 2] = tangent[2];
    m->out[4 * i + 3] = sign;
}


int mikk_generate_triangles(const int n_faces,
                            const float *positions,
                            const float *normals,
                            const float *uvs,
                            float *out)
{
    MeshData data;
    data.n_faces = n_faces;
    data.positions = positions;
    data.normals = normals;
    data.uvs = uvs;
    data.out = out;

    SMikkTSpaceInterface iface;
    memset(&iface, 0, sizeof(iface));
    iface.m_getNumFaces = get_num_faces;
    iface.m_getNumVerticesOfFace = get_num_vertices_of_face;
    iface.m_getPosition = get_position;
    iface.m_getNormal = get_normal;
    iface.m_getTexCoord = get_texcoord;
    iface.m_setTSpaceBasic = set_tangent;

    SMikkTSpaceContext ctx;
    ctx.m_pInterface = &iface;
    ctx.m_pUserData = &data;

    return genTangSpaceDefault(&ctx);
}

/* Strict inherited-UV callers verify the loaded library against these sources. */
#ifndef INHERITED_UV_MIKK_SHA256
#define INHERITED_UV_MIKK_SHA256 "unverified"
#endif
const char *inherited_uv_mikk_source_sha256(void) {
    return INHERITED_UV_MIKK_SHA256;
}
