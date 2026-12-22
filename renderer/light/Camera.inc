// Offline only. Move the eye inside an in-memory, validated snapshot.
// Visibility was fixed by Bedrock at capture, so moving past the available
// chunks or turning around can reveal holes. Originals on disk are read-only.
static void moveEye(LightPass *p,const Constants *source) {
    const char *eye=getenv("BL_EYE");
    if(!eye)return;
    float x,y,z,yaw,pitch;
    if(sscanf(eye,"%f,%f,%f,%f,%f",&x,&y,&z,&yaw,&pitch)!=5)abort();
    if(!p->moved)p->moved=[NSMutableSet new];
    NSValue *key=[NSValue valueWithPointer:source];
    if([p->moved containsObject:key])return;
    [p->moved addObject:key];
    Constants c;
    memcpy(&c,source,sizeof(c));
    c.model.columns[3]-=(V4){x,y,z,0};
    float a=yaw*M_PI/180, b=pitch*M_PI/180;
    V3 forward=(V3){sinf(a)*cosf(b),sinf(b),cosf(a)*cosf(b)};
    V3 right=(V3){-cosf(a),0,sinf(a)};
    V3 up=simd_cross(right,forward);
    c.view=simd_transpose(simd_matrix(simd_make_float4(right,0),simd_make_float4(up,0),
                          simd_make_float4(-forward,0),(V4){0,0,0,1}));
    memcpy((void*)source,&c,sizeof(c));
}
