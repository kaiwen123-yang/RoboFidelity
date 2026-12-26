// Build with the pinned scalar and Warp bodies assembled by tools/rf_engine26.py.
// All addresses remain in the original private order. No long-lived changed permutation.
extern "C" int rf_hybrid26(const void* model, int n, const int* order, const int* sub,
    float* q, float* v, float* warm, const float* ctrl, const float* down, float* xy,
    float* pos, float* load, float* clear, int* it, int part, void* stream) {
  if (!model || !sub || !order || n<=0 || n%1024) return int(cudaErrorInvalidValue);
  Job j{n,30,1e-8f,1e-3f,sub,q,v,warm,ctrl,down,xy,pos,load,nullptr,nullptr,clear,it};
  auto* m=(const go2::Model<float>*)model;
  auto s=(cudaStream_t)stream;
  if (part==0) {
    cooperative::mapped26<<<n/4,32,0,s>>>(m,j,order);
  } else if (part==1) {
    routed<<<3*n/1024,256,0,s>>>(m,j,order+n/4);
  } else return int(cudaErrorInvalidValue);
  return cudaGetLastError();
}
