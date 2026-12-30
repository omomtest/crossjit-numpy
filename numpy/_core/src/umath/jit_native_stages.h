/* NumPy domain validation, capability binding and runtime object bridge. */
static int numpy_crossjit_stage_contiguous(NumpyCrossJitArrayFact *);
static int
numpy_crossjit_stage_c_order(const NumpyCrossJitArrayFact *fact)
{
    npy_uintp previous=NPY_MAX_UINTP;
    for (uint8_t axis=0;axis<fact->ndim;axis++) {
        npy_intp stride=fact->strides[axis];
        if (fact->dimensions[axis]<=1 || stride==0) continue;
        npy_uintp magnitude=stride<0?(npy_uintp)0-(npy_uintp)stride:(npy_uintp)stride;
        if (magnitude>previous) return 0;
        previous=magnitude;
    }
    return 1;
}
static int
numpy_crossjit_constant_fact(PyObject *object, NumpyCrossJitArrayFact *fact)
{
    memset(fact,0,sizeof(*fact));
    int kind=0;
    if (object && object==npy_static_pydata._NoValue) kind=5;
    else if (object==Py_None) kind=2;
    else if (PyBool_Check(object)) {kind=3;fact->ndim=1;fact->dimensions[0]=object==Py_True;}
    else if (PyLong_CheckExact(object)) {
        kind=1;fact->ndim=1;fact->dimensions[0]=PyLong_AsLongLong(object);
        if (PyErr_Occurred()) {PyErr_Clear();return 0;}
    }
    else if (PyTuple_CheckExact(object) && PyTuple_GET_SIZE(object)<=NPY_MAXDIMS) {
        kind=4;fact->ndim=PyTuple_GET_SIZE(object);
        for (uint8_t i=0;i<fact->ndim;i++) {
            PyObject *item=PyTuple_GET_ITEM(object,i);
            if (!PyLong_CheckExact(item)) return 0;
            fact->dimensions[i]=PyLong_AsLongLong(item);
            if (PyErr_Occurred()) {PyErr_Clear();return 0;}
        }
    }
    fact->typenum=-kind;
    return kind;
}

static int
numpy_crossjit_stage_reduction(const PyJitNodeRef *node,
    const NumpyCrossJitArrayFact *input, NumpyCrossJitStage *stage)
{
    int positional=PyJit_NodeGetPositionalCount(node);
    int count=PyJit_NodeGetOperandCount(node);
    PyObject *names=PyJit_NodeGetKeywordNames(node);
    PyObject *axis=NULL,*keep=NULL;
    int public_reduce=stage->semantic_op>=NUMPY_CROSSJIT_SUM;
    int maximum=stage->semantic_op==NUMPY_CROSSJIT_MAX || stage->semantic_op==NUMPY_CROSSJIT_AMAX;
    if (positional>(maximum?6:7)) return 0;
    for (int arg=1;arg<count;arg++) {
        PyObject *value=PyJit_ValueGetObservedObject(PyJit_NodeGetOperand(node,arg));
        if (!value) return 0;
        const char *name=NULL;
        if (arg<positional) {
            static const char *sum_names[]={"axis","dtype","out","keepdims","initial","where"};
            static const char *max_names[]={"axis","out","keepdims","initial","where"};
            name=(maximum?max_names:sum_names)[arg-1];
        }
        else {
            PyObject *key=PyTuple_GET_ITEM(names,arg-positional);
            if (!PyUnicode_CheckExact(key)) return 0;
            name=PyUnicode_AsUTF8(key);
            if (!name) return 0;
        }
        if (strcmp(name,"axis")==0) {if (axis) return 0;axis=value;}
        else if (strcmp(name,"keepdims")==0) {if (keep) return 0;keep=value;}
        else if (strcmp(name,"dtype")==0 || strcmp(name,"out")==0) {if (value!=Py_None) return 0;}
        else if (strcmp(name,"initial")==0) {if (!value || value!=npy_static_pydata._NoValue) return 0;}
        else if (strcmp(name,"where")==0) {if (value!=Py_True && !(public_reduce && value==npy_static_pydata._NoValue)) return 0;}
        else return 0;
    }
    stage->keepdims=keep==Py_True;
    if (keep && keep!=Py_True && keep!=Py_False && !(public_reduce && keep==npy_static_pydata._NoValue)) return 0;
    npy_bool flags[NPY_MAXDIMS]={0};
    if (axis==Py_None || (!axis && public_reduce)) {
        for (uint8_t i=0;i<input->ndim;i++) stage->axes[stage->axis_count++]=i;
    }
    else if (!axis || PyLong_CheckExact(axis)) {
        long long value=axis?PyLong_AsLongLong(axis):0;
        if (PyErr_Occurred()) {PyErr_Clear();return 0;}
        if (value<0) value+=input->ndim;
        if (value<0 || value>=input->ndim) return 0;
        stage->axes[stage->axis_count++]=value;
    }
    else if (PyTuple_CheckExact(axis) && PyTuple_GET_SIZE(axis)<=input->ndim) {
        for (Py_ssize_t i=0;i<PyTuple_GET_SIZE(axis);i++) {
            PyObject *value=PyTuple_GET_ITEM(axis,i);
            if (!PyLong_CheckExact(value)) return 0;
            long long ax=PyLong_AsLongLong(value);
            if (PyErr_Occurred()) {PyErr_Clear();return 0;}
            if (ax<0) ax+=input->ndim;
            if (ax<0 || ax>=input->ndim) return 0;
            stage->axes[stage->axis_count++]=ax;
        }
    }
    else return 0;
    for (uint8_t i=0;i<stage->axis_count;i++) {
        int axis_value=stage->axes[i];
        if (flags[axis_value] || input->dimensions[axis_value]==0) return 0;
        flags[axis_value]=1;
    }
    /* Output KEEPORDER is currently proven only for C-compatible input axes. */
    npy_uintp previous=NPY_MAX_UINTP;
    for (uint8_t i=0;i<input->ndim;i++) {
        npy_intp stride=input->strides[i];
        npy_uintp magnitude=stride<0?(npy_uintp)0-(npy_uintp)stride:(npy_uintp)stride;
        if (input->dimensions[i]>1 && stride) {if (magnitude>previous) return 0;previous=magnitude;}
    }
    stage->domain.typenum=input->typenum;
    for (uint8_t i=0;i<input->ndim;i++) {
        if (!flags[i] || stage->keepdims) stage->domain.dimensions[stage->domain.ndim++]=flags[i]?1:input->dimensions[i];
    }
    stage->scalar_result=stage->domain.ndim==0;
    return numpy_crossjit_stage_contiguous(&stage->domain);
}

static int
numpy_crossjit_stage_contiguous(NumpyCrossJitArrayFact *fact)
{
    npy_intp stride = numpy_crossjit_dtype_width(fact->typenum);
    fact->c_contiguous = fact->native_byteorder = fact->aligned = 1;
    for (int axis = fact->ndim-1; axis >= 0; axis--) {
        fact->strides[axis] = stride;
        if (fact->dimensions[axis] < 0 ||
                (fact->dimensions[axis] && stride > NPY_MAX_INTP/fact->dimensions[axis])) return 0;
        stride *= fact->dimensions[axis];
    }
    return 1;
}

static int
numpy_crossjit_stage_shape(NumpyCrossJitOp op,
                          const NumpyCrossJitArrayFact *left,
                          const NumpyCrossJitArrayFact *right,
                          NumpyCrossJitStage *stage)
{
    NumpyCrossJitArrayFact *out = &stage->domain;
    memset(out, 0, sizeof(*out));
    if (left->typenum != right->typenum ||
            !numpy_crossjit_supported_dtype(left->typenum)) return 0;
    out->typenum = left->typenum;
    if (op == NUMPY_CROSSJIT_MATMUL || op==NUMPY_CROSSJIT_DOT || op==NUMPY_CROSSJIT_DOT_PUBLIC) {
        if (left->typenum!=NPY_FLOAT && left->typenum!=NPY_DOUBLE) return 0;
        if (!left->ndim || !right->ndim) return 0;
        int lv=left->ndim==1, rv=right->ndim==1;
        int lb=lv?0:left->ndim-2, rb=rv?0:right->ndim-2;
        int batch=lb>rb?lb:rb;
        npy_intp n=left->dimensions[left->ndim-1];
        if (n != right->dimensions[right->ndim-(rv?1:2)]) return 0;
        if (batch+!lv+!rv > NPY_MAXDIMS) return 0;
        out->ndim=batch+!lv+!rv;
        for (int axis=0; axis<batch; axis++) {
            npy_intp l=axis<batch-lb?1:left->dimensions[axis-(batch-lb)];
            npy_intp r=axis<batch-rb?1:right->dimensions[axis-(batch-rb)];
            if (l!=r && l!=1 && r!=1) return 0;
            out->dimensions[axis]=l==1?r:l;
        }
        if (!lv) out->dimensions[batch]=left->dimensions[left->ndim-2];
        if (!rv) out->dimensions[batch+!lv]=right->dimensions[right->ndim-1];
        stage->scalar_result=lv&&rv;
    }
    else if (op == NUMPY_CROSSJIT_OUTER) {
        if (left->typenum != NPY_FLOAT && left->typenum != NPY_DOUBLE) return 0;
        if (left->ndim != 1 || right->ndim != 1) return 0;
        out->ndim = 2;
        out->dimensions[0] = left->dimensions[0];
        out->dimensions[1] = right->dimensions[0];
    }
    else if (op == NUMPY_CROSSJIT_ADD_OUTER) {
        if (!numpy_crossjit_stage_c_order(left) || !numpy_crossjit_stage_c_order(right)) return 0;
        if (left->ndim+right->ndim > NPY_MAXDIMS) return 0;
        out->ndim=left->ndim+right->ndim;
        if (!out->ndim) return 0;
        memcpy(out->dimensions,left->dimensions,left->ndim*sizeof(npy_intp));
        memcpy(out->dimensions+left->ndim,right->dimensions,right->ndim*sizeof(npy_intp));
    }
    else {
        if (!numpy_crossjit_stage_c_order(left) || !numpy_crossjit_stage_c_order(right)) return 0;
        out->ndim=left->ndim>right->ndim?left->ndim:right->ndim;
        for (int axis=0;axis<out->ndim;axis++) {
            int la=axis-(out->ndim-left->ndim), ra=axis-(out->ndim-right->ndim);
            npy_intp l=la<0?1:left->dimensions[la], r=ra<0?1:right->dimensions[ra];
            if (l!=r && l!=1 && r!=1) return 0;
            out->dimensions[axis]=l==1?r:l;
        }
        stage->scalar_result=out->ndim==0;
    }
    return numpy_crossjit_stage_contiguous(out);
}

static PyJitPrepareDecision
numpy_crossjit_build_stages(const PyJitRegionView *region, struct PyJitExecPlan *plan)
{
    struct PyJitGuardPlan *guards = plan->guards;
    guards->input_count = PyJit_RegionGetInputCount(region);
    guards->staged = 1;
    plan->stage_count = plan->node_count = PyJit_RegionGetNodeCount(region);
    if (!guards->input_count || guards->input_count > CJ_MAX_INPUTS ||
            !plan->stage_count || plan->stage_count > CJ_MAX_NODES) {
        return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
    }
    plan->stages = PyMem_Calloc(plan->stage_count, sizeof(NumpyCrossJitStage));
    if (plan->stages == NULL) {
        PyErr_NoMemory();
        return PYJIT_PREPARE_ERROR;
    }
    NumpyCrossJitArrayFact values[CJ_MAX_SLOTS]={{0}};
    for (uint8_t i=0;i<plan->stage_count;i++) {
        const PyJitNodeRef *node=PyJit_RegionGetNode(region,i);
        uint64_t semantic=PyJit_NodeGetSemanticId(node);
        int is_inplace = (semantic & NUMPY_CROSSJIT_INPLACE_FLAG) != 0;
        uint64_t base_sem = semantic & ~NUMPY_CROSSJIT_INPLACE_FLAG;
        if (!base_sem || (is_inplace && i + 1 != plan->stage_count)) {
            return PYJIT_PREPARE_UNSUPPORTED_NODE;
        }
        {
            int alias = numpy_crossjit_op_to_alias_index((int)(base_sem - 1));
            if (alias >= 0) {
                if (!numpy_crossjit_alias_valid(alias)) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
                guards->alias_mask |= (uint8_t)(1u << alias);
            }
        }
        if (numpy_crossjit_is_reduction(base_sem-1)) {
            for (uint8_t arg=1;arg<PyJit_NodeGetOperandCount(node);arg++) {
                int slot=numpy_crossjit_value_slot(region,i,PyJit_NodeGetOperand(node,arg));
                if (slot<0 || slot>=guards->input_count) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
                guards->constant_mask|=1u<<slot;
            }
        }
    }
    int dtype=-1;
    for (uint8_t i=0;i<guards->input_count;i++) {
        PyObject *object=PyJit_ValueGetObservedObject(PyJit_RegionGetInput(region,i)->value);
        if (guards->constant_mask&(1u<<i)) {
            int kind=object?numpy_crossjit_constant_fact(object,&guards->inputs[i]):0;
            if (!kind) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            guards->constant_kinds[i]=kind;
        }
        else if (object && PyArray_CheckExact(object)) {
            if (!numpy_crossjit_array_fact((PyArrayObject *)object,&values[i]) ||
                    !values[i].aligned || !values[i].native_byteorder ||
                    !numpy_crossjit_supported_dtype(values[i].typenum)) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            if (dtype!=-1 && values[i].typenum!=dtype) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            dtype=values[i].typenum;
            guards->inputs[i]=values[i];
        }
        else if (object && (PyFloat_CheckExact(object) || PyLong_CheckExact(object) ||
                           Py_TYPE(object)==&PyDoubleArrType_Type || Py_TYPE(object)==&PyFloatArrType_Type || numpy_crossjit_int64_class(object))) {
            guards->scalar_mask|=1u<<i;
            if (numpy_crossjit_int64_class(object)) {
                guards->numpy_int_scalar_mask|=1u<<i;
                if (numpy_crossjit_int64_class(object)==2) guards->numpy_longlong_scalar_mask|=1u<<i;
            }
            if (PyLong_CheckExact(object)) {
                (void)PyLong_AsLongLong(object);
                if (PyErr_Occurred()) {PyErr_Clear();return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;}
                guards->int_scalar_mask|=1u<<i;
            }
            if (Py_TYPE(object)==&PyDoubleArrType_Type) guards->double_scalar_mask|=1u<<i;
            if (Py_TYPE(object)==&PyFloatArrType_Type) guards->float_scalar_mask|=1u<<i;
        }
        else return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
    }
    /* A floating default cannot establish the promotion/publication contract
     * for integer-only NumPy scalars (minimum/maximum preserve integer dtype). */
    if (dtype<0 && guards->scalar_mask && guards->scalar_mask==
            (guards->numpy_int_scalar_mask|guards->int_scalar_mask))
        return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
    if (dtype<0) dtype=guards->float_scalar_mask?NPY_FLOAT:NPY_DOUBLE;
    if (guards->double_scalar_mask && dtype!=NPY_DOUBLE) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
    int floating=dtype==NPY_FLOAT || dtype==NPY_DOUBLE;
    if (!floating && (guards->scalar_mask&~(guards->int_scalar_mask|guards->numpy_int_scalar_mask))) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
    for (uint8_t i=0;i<guards->input_count;i++) {
        if (guards->numpy_int_scalar_mask&(1u<<i)) {
            int expected_int = (guards->numpy_longlong_scalar_mask & (1u<<i)) ? NPY_LONGLONG : NPY_LONG;
            if (dtype!=NPY_DOUBLE && dtype!=expected_int) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
        }
        if (guards->scalar_mask&(1u<<i)) {
            PyObject *object=PyJit_ValueGetObservedObject(PyJit_RegionGetInput(region,i)->value);
            if ((guards->int_scalar_mask&(1u<<i)) && !numpy_crossjit_safe_int_scalar(object,dtype)) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            values[i].typenum=dtype;
            guards->inputs[i].typenum=dtype;
        }
    }
    CjRawNode raw_nodes[CJ_MAX_NODES];
    memset(raw_nodes, 0, sizeof(raw_nodes));
    int hybrid_ok = 1;
    int contraction_out_ndim = -1;
    for (uint8_t i=0;i<plan->stage_count;i++) {
        const PyJitNodeRef *node=PyJit_RegionGetNode(region,i);
        uint64_t semantic=PyJit_NodeGetSemanticId(node);
        int is_inplace = (semantic & NUMPY_CROSSJIT_INPLACE_FLAG) != 0;
        uint64_t base_sem = semantic & ~NUMPY_CROSSJIT_INPLACE_FLAG;
        if (!base_sem || (is_inplace && i + 1 != plan->stage_count)) {
            return PYJIT_PREPARE_UNSUPPORTED_NODE;
        }
        NumpyCrossJitOp op = (NumpyCrossJitOp)(base_sem - 1);
        int builtin=-1;
        if (op<=NUMPY_CROSSJIT_TRUE_DIVIDE) builtin=op;
        else if (op==NUMPY_CROSSJIT_NEGATIVE) builtin=4;
        else if (op==NUMPY_CROSSJIT_MINIMUM) builtin=5;
        else if (op==NUMPY_CROSSJIT_MAXIMUM) builtin=6;
        else if (op==NUMPY_CROSSJIT_SQRT) builtin=7;
        else if (op==NUMPY_CROSSJIT_EXP) builtin=8;
        else if (op==NUMPY_CROSSJIT_TANH) builtin=9;
        else if (op==NUMPY_CROSSJIT_MATMUL || op==NUMPY_CROSSJIT_DOT || op==NUMPY_CROSSJIT_DOT_PUBLIC) builtin=10;
        else if (op==NUMPY_CROSSJIT_OUTER) {
            builtin=2;
            guards->alias_mask |= (uint8_t)(1u << NUMPY_CROSSJIT_OUTER_ALIAS_INDEX);
        }
        else if (op==NUMPY_CROSSJIT_ABS) builtin=11;
        else if (op==NUMPY_CROSSJIT_ADD_OUTER || op==NUMPY_CROSSJIT_ADD_REDUCE || op==NUMPY_CROSSJIT_SUM) builtin=0;
        else if (numpy_crossjit_is_reduction(op)) builtin=6;
        if (builtin>=0) {
            if (!numpy_crossjit_builtin_unchanged(builtin)) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            guards->builtin_ufunc_mask|=1u<<builtin;
        }
        uint8_t kernel=0;
        int integer_minmax=!floating && (op==NUMPY_CROSSJIT_MINIMUM || op==NUMPY_CROSSJIT_MAXIMUM);
        if (integer_minmax) kernel=op==NUMPY_CROSSJIT_MINIMUM?CJ_OP_MINIMUM:CJ_OP_MAXIMUM;
        int has_kernel_op = integer_minmax || numpy_crossjit_kernel_op(base_sem, dtype, &kernel);
        if (op!=NUMPY_CROSSJIT_MATMUL && op!=NUMPY_CROSSJIT_DOT && op!=NUMPY_CROSSJIT_DOT_PUBLIC &&
                op!=NUMPY_CROSSJIT_ADD_OUTER && op!=NUMPY_CROSSJIT_OUTER &&
                !numpy_crossjit_is_reduction(op) &&
                op!=NUMPY_CROSSJIT_SQRT && op!=NUMPY_CROSSJIT_EXP && op!=NUMPY_CROSSJIT_TANH &&
                !has_kernel_op) return PYJIT_PREPARE_UNSUPPORTED_NODE;
        NumpyCrossJitStage *stage=&plan->stages[i];
        int left=numpy_crossjit_value_slot(region,i,PyJit_NodeGetOperand(node,0));
        const PyJitValueRef *rv=PyJit_NodeGetOperand(node,1);
        int right=rv?numpy_crossjit_value_slot(region,i,rv):left;
        if (left<0 || right<0 || left>=guards->input_count+i || right>=guards->input_count+i) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
        if (is_inplace) {
            if (!floating || left >= guards->input_count || (guards->scalar_mask & (1u << left))) {
                return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            }
            plan->inplace_root = 1;
            plan->inplace_dst_slot = (uint8_t)left;
        }
        stage->semantic_op=op;stage->left=left;stage->right=right;stage->output=guards->input_count+i;
        if (op==NUMPY_CROSSJIT_SQRT || op==NUMPY_CROSSJIT_EXP || op==NUMPY_CROSSJIT_TANH || op==NUMPY_CROSSJIT_ABS) {
            if (!floating && op != NUMPY_CROSSJIT_ABS) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            const NumpyCrossJitArrayFact *input=&values[left];
            if (input->ndim>1 && !input->c_contiguous && op != NUMPY_CROSSJIT_ABS) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            if (!numpy_crossjit_stage_shape(NUMPY_CROSSJIT_ADD,input,input,stage)) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            if (op != NUMPY_CROSSJIT_ABS) {
                PyUFuncObject *ufunc=(PyUFuncObject *)(op==NUMPY_CROSSJIT_SQRT?crossjit_state.sqrt:
                    op==NUMPY_CROSSJIT_EXP?crossjit_state.exp:crossjit_state.tanh);
                for (int j=0;j<ufunc->ntypes;j++) {
                    if (ufunc->types[2*j]==dtype && ufunc->types[2*j+1]==dtype && ufunc->data[j]==NULL) {
                        stage->unary_entry=ufunc->functions[j];stage->unary_index=j;break;
                    }
                }
                if (!stage->unary_entry) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            }
        }
        else if (numpy_crossjit_is_reduction(op)) {
            if (!floating) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            if (!numpy_crossjit_stage_reduction(node,&values[left],stage)) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
        }
        else {
            if ((left<guards->input_count && (guards->constant_mask&(1u<<left))) ||
                (right<guards->input_count && (guards->constant_mask&(1u<<right)))) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            if (!numpy_crossjit_stage_shape(op,&values[left],&values[right],stage)) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
        }
        values[stage->output]=stage->domain;
        plan->nodes[i]=(CjKernelNode){(uint8_t)op,(uint8_t)left,(uint8_t)right,stage->output};

        /* Populate CjRawNode for unified hybrid graph optimization (cj_graph.h). */
        CjRawNode *rn = &raw_nodes[i];
        rn->left = (uint8_t)left;
        rn->right = (uint8_t)right;
        rn->output = stage->output;
        rn->is_inplace = (uint8_t)is_inplace;
        rn->provider_op = (uint16_t)op;
        rn->orig_index = (uint16_t)i;
        if (op == NUMPY_CROSSJIT_MATMUL || op == NUMPY_CROSSJIT_DOT ||
            op == NUMPY_CROSSJIT_DOT_PUBLIC || op == NUMPY_CROSSJIT_OUTER) {
            rn->kind = CJ_STAGE_CONTRACTION;
            rn->is_unary = 0;
            if (contraction_out_ndim < 0) {
                contraction_out_ndim = (int)stage->domain.ndim;
            }
        }
        else if (numpy_crossjit_is_reduction(op)) {
            rn->kind = CJ_STAGE_REDUCTION;
            rn->is_unary = 1;
        }
        else if (op == NUMPY_CROSSJIT_ADD_OUTER) {
            rn->kind = CJ_STAGE_NATIVE_OP;
            rn->is_unary = 0;
        }
        else if (has_kernel_op) {
            rn->kind = CJ_STAGE_FUSED_EW;
            rn->ew_op = kernel;
            rn->is_unary = (op == NUMPY_CROSSJIT_NEGATIVE || op == NUMPY_CROSSJIT_SQRT ||
                            op == NUMPY_CROSSJIT_EXP || op == NUMPY_CROSSJIT_TANH ||
                            op == NUMPY_CROSSJIT_ABS) ? 1 : 0;
        }
        else {
            hybrid_ok = 0;
        }

        if (op!=NUMPY_CROSSJIT_MATMUL && op!=NUMPY_CROSSJIT_DOT && op!=NUMPY_CROSSJIT_DOT_PUBLIC &&
            op!=NUMPY_CROSSJIT_ADD_OUTER && op!=NUMPY_CROSSJIT_OUTER &&
            !numpy_crossjit_is_reduction(op) &&
            op!=NUMPY_CROSSJIT_SQRT && op!=NUMPY_CROSSJIT_EXP && op!=NUMPY_CROSSJIT_TANH &&
            op!=NUMPY_CROSSJIT_ABS)
            numpy_crossjit_select_native_loop(kernel,dtype,&stage->loop);
        if (op==NUMPY_CROSSJIT_ADD_OUTER) numpy_crossjit_select_native_loop(CJ_OP_ADD,dtype,&stage->loop);
        if (integer_minmax && !stage->loop.entry) return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
    }
    /* Compute exact last-use release masks and final-stage buffer reuse. */
    plan->output_slot = guards->input_count + plan->stage_count - 1;
    guards->domain = values[plan->output_slot];
    uint8_t last_use[CJ_MAX_SLOTS];
    memset(last_use, 0xFF, sizeof(last_use));
    for (uint8_t i = 0; i < plan->stage_count; i++) {
        NumpyCrossJitStage *st = &plan->stages[i];
        int is_unary = (st->unary_entry != NULL ||
                        numpy_crossjit_is_reduction(st->semantic_op) ||
                        st->semantic_op == NUMPY_CROSSJIT_NEGATIVE);
        last_use[st->left] = i;
        if (!is_unary) {
            last_use[st->right] = i;
        }
    }
    for (uint8_t i = 0; i + 1 < plan->stage_count; i++) {
        uint8_t slot = plan->stages[i].output;
        uint8_t lu = last_use[slot];
        if (lu < plan->stage_count) {
            plan->stage_release_mask[lu] |= (UINT64_C(1) << slot);
        }
        else {
            plan->stage_release_mask[i] |= (UINT64_C(1) << slot);
        }
    }
    plan->reuse_final_loop = 0;
    if (plan->stage_count >= 2) {
        uint8_t i = plan->stage_count - 1;
        NumpyCrossJitStage *last = &plan->stages[i];
        NumpyCrossJitStage *prev = &plan->stages[i - 1];
        if ((last->unary_entry || last->loop.entry) && !last->scalar_result &&
            last_use[prev->output] == i &&
            prev->domain.typenum == last->domain.typenum &&
            prev->domain.ndim == last->domain.ndim &&
            memcmp(prev->domain.dimensions, last->domain.dimensions,
                   last->domain.ndim * sizeof(npy_intp)) == 0 &&
            memcmp(prev->domain.strides, last->domain.strides,
                   last->domain.ndim * sizeof(npy_intp)) == 0) {
            plan->reuse_final_loop = 1;
            plan->stage_release_mask[i] &= ~(UINT64_C(1) << prev->output);
        }
    }
    /* Analytical v4/v5 admission for multi-stage, store-fused BLAS, and inplace BLAS regions. */
    PyJitRegionContext rctx = { .struct_size = sizeof(PyJitRegionContext) };
    int has_rctx = (PyJit_RegionGetContext(region, &rctx) == 0);
    int admit = 0;
    if (plan->stage_count >= 2) {
        uint64_t elems = numpy_crossjit_domain_elements(&plan->stages[plan->stage_count - 1].domain);
        if (elems >= 16 || plan->inplace_root || (has_rctx && (rctx.in_counted_loop || rctx.store_subscr_follows))) {
            admit = 1;
        }
    }
    else if (plan->stage_count == 1) {
        uint64_t elems = numpy_crossjit_domain_elements(&plan->stages[0].domain);
        uint8_t op = plan->stages[0].semantic_op;
        if (has_rctx && rctx.store_subscr_follows &&
            (op == NUMPY_CROSSJIT_MATMUL || op == NUMPY_CROSSJIT_DOT || op == NUMPY_CROSSJIT_DOT_PUBLIC)) {
            admit = 1;
        }
        else if (op == NUMPY_CROSSJIT_MATMUL &&
                 values[plan->stages[0].left].ndim >= 3 &&
                 values[plan->stages[0].right].ndim == 2 &&
                 elems >= 256) {
            admit = 1;
        }
        else if (has_rctx && rctx.in_counted_loop && elems >= 256 &&
            op != NUMPY_CROSSJIT_DOT && op != NUMPY_CROSSJIT_DOT_PUBLIC &&
            op != NUMPY_CROSSJIT_MATMUL) {
            admit = 1;
        }
    }
    if (!admit) {
        return PYJIT_PREPARE_UNPROFITABLE;
    }
    /* Build unified Generator Hybrid Plan (contraction absorption + EW clustering). */
    if (hybrid_ok && floating) {
        uint64_t non_accum_mask = 0;
        if (contraction_out_ndim >= 0) {
            for (uint8_t s = 0; s < guards->input_count + plan->stage_count; s++) {
                if (values[s].ndim != (uint8_t)contraction_out_ndim) {
                    non_accum_mask |= (UINT64_C(1) << s);
                }
            }
        }
        plan->hybrid = PyMem_Calloc(1, sizeof(CjHybridPlan));
        if (plan->hybrid == NULL) {
            PyErr_NoMemory();
            return PYJIT_PREPARE_ERROR;
        }
        if (!cj_hybrid_build_plan(
                guards->input_count, guards->scalar_mask, non_accum_mask,
                raw_nodes, plan->stage_count, plan->output_slot,
                1 /* enable_blas_absorb */, plan->hybrid)) {
            PyMem_Free(plan->hybrid);
            plan->hybrid = NULL;
        }
    }
    if (plan->inplace_root && plan->hybrid == NULL) {
        return PYJIT_PREPARE_UNSUPPORTED_NODE;
    }
    /* P3.2: enable shape-polymorphic execution for macro-op stages (eliminates
     * shape guard misses in variable-size loops like lenet/lu/cholesky). */
    guards->shape_polymorphic = 1;
    crossjit_stats.stage_plans_built++;
    return PYJIT_PREPARE_ACCEPT;
}

static void
numpy_crossjit_stage_matmul(const NumpyCrossJitArrayFact *left,
                            const NumpyCrossJitArrayFact *right,
                            const NumpyCrossJitArrayFact *out,
                            char *lp, char *rp, char *op)
{
    int lv=left->ndim==1,rv=right->ndim==1;
    int lb=lv?0:left->ndim-2,rb=rv?0:right->ndim-2;
    int batch=lb>rb?lb:rb;
    npy_intp count=1;
    for (int axis=0;axis<batch;axis++) count*=out->dimensions[axis];
    npy_intp dims[4]={1,lv?1:left->dimensions[left->ndim-2],left->dimensions[left->ndim-1],rv?1:right->dimensions[right->ndim-1]};
    npy_intp width=out->typenum==NPY_FLOAT?sizeof(float):sizeof(double);
    npy_intp steps[9]={0,0,0,lv?0:left->strides[left->ndim-2],left->strides[left->ndim-1],
        right->strides[right->ndim-(rv?1:2)],rv?0:right->strides[right->ndim-1],rv?width:dims[3]*width,width};
    for (npy_intp index=0;index<count;index++) {
        npy_intp remainder=index,lo=0,ro=0,oo=0;
        for (int axis=batch-1;axis>=0;axis--) {
            npy_intp coordinate=remainder%out->dimensions[axis];remainder/=out->dimensions[axis];
            int la=axis-(batch-lb),ra=axis-(batch-rb);
            if (la>=0 && left->dimensions[la]!=1) lo+=coordinate*left->strides[la];
            if (ra>=0 && right->dimensions[ra]!=1) ro+=coordinate*right->strides[ra];
            oo+=coordinate*out->strides[axis];
        }
        char *args[3]={lp+lo,rp+ro,op+oo};
        native_packing_active=crossjit_stats.diagnostics_enabled;
        if (out->typenum==NPY_DOUBLE) DOUBLE_matmul(args,dims,steps,NULL);
        else FLOAT_matmul(args,dims,steps,NULL);
        native_packing_active=0;
        if (PyErr_Occurred()) return;
    }
}

/* Opt 2: Zero-allocation direct reduction for sum/max (eliminates 2x PyArray_New
 * + NpyIter overhead per stage call in conv2d_bias, lenet, resnet, softmax). */
static int
numpy_crossjit_fast_reduce(
    const NumpyCrossJitArrayFact *in, const char *in_ptr,
    const NumpyCrossJitArrayFact *out, char *out_ptr,
    uint8_t axis_count, const int *axes, uint8_t keepdims, int is_sum)
{
    int typenum = in->typenum;
    if (typenum != NPY_DOUBLE && typenum != NPY_FLOAT) {
        return 0;
    }
    int ndim = in->ndim;
    if (ndim == 0) {
        return 0;
    }
    npy_bool reduced[NPY_MAXDIMS] = {0};
    for (uint8_t a = 0; a < axis_count; a++) {
        reduced[axes[a]] = 1;
    }
    npy_intp out_st_for_in[NPY_MAXDIMS] = {0};
    int out_ax = 0;
    for (int d = 0; d < ndim; d++) {
        if (!reduced[d]) {
            out_st_for_in[d] = out->strides[out_ax++];
        }
        else if (keepdims) {
            out_st_for_in[d] = 0;
            out_ax++;
        }
    }
    npy_intp total_in = 1;
    for (int d = 0; d < ndim; d++) {
        if (in->dimensions[d] == 0) return 0;
        total_in *= in->dimensions[d];
    }
    /* Fast path A: full contiguous reduction -> scalar (small/medium only;
     * large reductions delegate to NumPy's SIMD pairwise reducer). */
    if (axis_count == (uint8_t)ndim && in->c_contiguous) {
        if (total_in > 4096) {
            return 0;
        }
        if (typenum == NPY_DOUBLE) {
            const double *p = (const double *)in_ptr;
            if (is_sum) {
                double acc = 0.0;
                for (npy_intp k = 0; k < total_in; k++) acc += p[k];
                *(double *)out_ptr = acc;
            }
            else {
                double m = p[0];
                for (npy_intp k = 1; k < total_in; k++) {
                    double v = p[k];
                    if (v > m || npy_isnan(v)) {
                        if (!npy_isnan(m)) m = v;
                    }
                }
                *(double *)out_ptr = m;
            }
        }
        else {
            const float *p = (const float *)in_ptr;
            if (is_sum) {
                float acc = 0.0f;
                for (npy_intp k = 0; k < total_in; k++) acc += p[k];
                *(float *)out_ptr = acc;
            }
            else {
                float m = p[0];
                for (npy_intp k = 1; k < total_in; k++) {
                    float v = p[k];
                    if (v > m || npy_isnan(v)) {
                        if (!npy_isnan(m)) m = v;
                    }
                }
                *(float *)out_ptr = m;
            }
        }
        return 1;
    }
    /* Fast path B: innermost axis kept & contiguous (conv2d_bias, lenet, resnet). */
    int inner_ax = ndim - 1;
    npy_intp inner_n = in->dimensions[inner_ax];
    npy_intp elem_bytes = (typenum == NPY_DOUBLE) ? (npy_intp)sizeof(double) : (npy_intp)sizeof(float);
    if (!reduced[inner_ax] && in->strides[inner_ax] == elem_bytes &&
        out_st_for_in[inner_ax] == elem_bytes) {
        npy_intp outer_n = total_in / inner_n;
        npy_intp coords[NPY_MAXDIMS] = {0};
        npy_intp in_off = 0, out_off = 0;
        int red_nonzero = 0;
        for (npy_intp o = 0; o < outer_n; o++) {
            const char *src = in_ptr + in_off;
            char *dst = out_ptr + out_off;
            if (red_nonzero == 0) {
                memcpy(dst, src, (size_t)inner_n * (size_t)elem_bytes);
            }
            else if (typenum == NPY_DOUBLE) {
                const double *sp = (const double *)src;
                double *dp = (double *)dst;
                if (is_sum) {
                    for (npy_intp k = 0; k < inner_n; k++) dp[k] += sp[k];
                }
                else {
                    for (npy_intp k = 0; k < inner_n; k++) {
                        double a = dp[k], b = sp[k];
                        dp[k] = (a >= b || npy_isnan(a)) ? a : b;
                    }
                }
            }
            else {
                const float *sp = (const float *)src;
                float *dp = (float *)dst;
                if (is_sum) {
                    for (npy_intp k = 0; k < inner_n; k++) dp[k] += sp[k];
                }
                else {
                    for (npy_intp k = 0; k < inner_n; k++) {
                        float a = dp[k], b = sp[k];
                        dp[k] = (a >= b || npy_isnan(a)) ? a : b;
                    }
                }
            }
            for (int d = inner_ax - 1; d >= 0; d--) {
                if (reduced[d] && coords[d] == 0) red_nonzero++;
                coords[d]++;
                in_off += in->strides[d];
                out_off += out_st_for_in[d];
                if (coords[d] < in->dimensions[d]) break;
                coords[d] = 0;
                if (reduced[d]) red_nonzero--;
                in_off -= in->dimensions[d] * in->strides[d];
                out_off -= in->dimensions[d] * out_st_for_in[d];
            }
        }
        return 1;
    }
    /* Fast path C: innermost axis reduced (e.g. softmax axis=-1).
     * Keep for small/medium reductions to avoid NpyIter overhead; delegate
     * large innermost-axis reductions to NumPy's SIMD pairwise reducer. */
    if (reduced[inner_ax]) {
        if (inner_n > 64 && total_in > 8192) {
            return 0;
        }
        npy_intp outer_n = total_in / inner_n;
        npy_intp coords[NPY_MAXDIMS] = {0};
        npy_intp in_off = 0, out_off = 0;
        npy_intp in_ist = in->strides[inner_ax];
        int red_nonzero = 0;
        for (npy_intp o = 0; o < outer_n; o++) {
            const char *src = in_ptr + in_off;
            char *dst = out_ptr + out_off;
            if (typenum == NPY_DOUBLE) {
                double val;
                if (is_sum) {
                    val = (red_nonzero == 0) ? 0.0 : *(double *)dst;
                    if (in_ist == (npy_intp)sizeof(double)) {
                        const double *sp = (const double *)src;
                        for (npy_intp k = 0; k < inner_n; k++) val += sp[k];
                    }
                    else {
                        for (npy_intp k = 0; k < inner_n; k++) val += *(const double *)(src + k * in_ist);
                    }
                }
                else {
                    val = (red_nonzero == 0) ? *(const double *)src : *(double *)dst;
                    npy_intp k0 = (red_nonzero == 0) ? 1 : 0;
                    for (npy_intp k = k0; k < inner_n; k++) {
                        double b = *(const double *)(src + k * in_ist);
                        val = (val >= b || npy_isnan(val)) ? val : b;
                    }
                }
                *(double *)dst = val;
            }
            else {
                float val;
                if (is_sum) {
                    val = (red_nonzero == 0) ? 0.0f : *(float *)dst;
                    if (in_ist == (npy_intp)sizeof(float)) {
                        const float *sp = (const float *)src;
                        for (npy_intp k = 0; k < inner_n; k++) val += sp[k];
                    }
                    else {
                        for (npy_intp k = 0; k < inner_n; k++) val += *(const float *)(src + k * in_ist);
                    }
                }
                else {
                    val = (red_nonzero == 0) ? *(const float *)src : *(float *)dst;
                    npy_intp k0 = (red_nonzero == 0) ? 1 : 0;
                    for (npy_intp k = k0; k < inner_n; k++) {
                        float b = *(const float *)(src + k * in_ist);
                        val = (val >= b || npy_isnan(val)) ? val : b;
                    }
                }
                *(float *)dst = val;
            }
            for (int d = inner_ax - 1; d >= 0; d--) {
                if (reduced[d] && coords[d] == 0) red_nonzero++;
                coords[d]++;
                in_off += in->strides[d];
                out_off += out_st_for_in[d];
                if (coords[d] < in->dimensions[d]) break;
                coords[d] = 0;
                if (reduced[d]) red_nonzero--;
                in_off -= in->dimensions[d] * in->strides[d];
                out_off -= in->dimensions[d] * out_st_for_in[d];
            }
        }
        return 1;
    }
    return 0;
}

typedef struct {
    struct PyJitExecPlan *plan;
    char *data[CJ_MAX_SLOTS];
    union {double d;float f;npy_int64 i64;npy_int32 i32;}
        scalar_results[CJ_MAX_SLOTS];
    uint8_t heap_owned[CJ_MAX_SLOTS];
    NumpyCrossJitArrayFact rt_facts[CJ_MAX_SLOTS];
    const NumpyCrossJitArrayFact *values[CJ_MAX_SLOTS];
    PyArrayObject *output;
    char barrier;
} NumpyCrossJitStageContext;

static PyJitResult
numpy_crossjit_invoke_stage(NumpyCrossJitStageContext *context, uint8_t i)
{
    struct PyJitExecPlan *plan = context->plan;
    char **data = context->data;
    uint8_t *heap_owned = context->heap_owned;
    const NumpyCrossJitArrayFact **values = context->values;
    NumpyCrossJitStage *stage = &plan->stages[i];
    NumpyCrossJitArrayFact *fact = &context->rt_facts[stage->output];
    if (!plan->guards->shape_polymorphic) {
        *fact = stage->domain;
    }
    else {
        /* P3.2: compute stage output shape dynamically from runtime inputs. */
        NumpyCrossJitStage tmp_stage = *stage;
        if (numpy_crossjit_is_reduction(stage->semantic_op)) {
            const NumpyCrossJitArrayFact *in = values[stage->left];
            npy_bool flags[NPY_MAXDIMS] = {0};
            for (uint8_t a = 0; a < stage->axis_count; a++) {
                int ax = stage->axes[a];
                if (ax < 0 || ax >= in->ndim || in->dimensions[ax] == 0) {
                    return PYJIT_RESULT_MISS;
                }
                flags[ax] = 1;
            }
            if (!numpy_crossjit_stage_c_order(in)) return PYJIT_RESULT_MISS;
            memset(fact, 0, sizeof(*fact));
            fact->typenum = in->typenum;
            for (uint8_t d = 0; d < in->ndim; d++) {
                if (!flags[d] || stage->keepdims) {
                    fact->dimensions[fact->ndim++] = flags[d] ? 1 : in->dimensions[d];
                }
            }
            if ((fact->ndim == 0) != stage->scalar_result ||
                !numpy_crossjit_stage_contiguous(fact)) {
                return PYJIT_RESULT_MISS;
            }
        }
        else if (stage->unary_entry) {
            const NumpyCrossJitArrayFact *in = values[stage->left];
            if (in->ndim > 1 && !in->c_contiguous) return PYJIT_RESULT_MISS;
            if (!numpy_crossjit_stage_shape(NUMPY_CROSSJIT_ADD, in, in, &tmp_stage) ||
                tmp_stage.scalar_result != stage->scalar_result) {
                return PYJIT_RESULT_MISS;
            }
            *fact = tmp_stage.domain;
        }
        else {
            if (!numpy_crossjit_stage_shape((NumpyCrossJitOp)stage->semantic_op,
                                            values[stage->left], values[stage->right],
                                            &tmp_stage) ||
                tmp_stage.scalar_result != stage->scalar_result) {
                return PYJIT_RESULT_MISS;
            }
            *fact = tmp_stage.domain;
        }
    }
    uint64_t count = numpy_crossjit_domain_elements(fact);
    size_t width = numpy_crossjit_dtype_width(fact->typenum);
    if (count > NPY_MAX_INTP / width) {
        return PYJIT_RESULT_MISS;
    }
    int is_final = (i + 1 == plan->stage_count);
    int is_reused_prev = (plan->reuse_final_loop && i + 2 == plan->stage_count);
    /* Under shape_polymorphic, only reuse if runtime shapes match. */
    int can_reuse = plan->reuse_final_loop;
    if (can_reuse && is_final && plan->guards->shape_polymorphic) {
        const NumpyCrossJitArrayFact *prev_f = values[plan->stages[i - 1].output];
        if (prev_f->ndim != fact->ndim ||
            memcmp(prev_f->dimensions, fact->dimensions, (size_t)fact->ndim * sizeof(npy_intp)) != 0 ||
            memcmp(prev_f->strides, fact->strides, (size_t)fact->ndim * sizeof(npy_intp)) != 0) {
            return PYJIT_RESULT_MISS;
        }
    }
    if (can_reuse && is_final) {
        data[stage->output] = data[plan->stages[i - 1].output];
    }
    else if ((is_final || is_reused_prev) && !stage->scalar_result) {
        context->output = (PyArrayObject *)PyArray_SimpleNew(
            fact->ndim, fact->dimensions, fact->typenum);
        if (!context->output) {
            return PYJIT_RESULT_ERROR;
        }
        data[stage->output] = PyArray_BYTES(context->output);
        crossjit_stats.output_allocations++;
    }
    else if (stage->scalar_result) {
        if (fact->typenum == NPY_FLOAT) data[stage->output] = (char *)&context->scalar_results[stage->output].f;
        else if (fact->typenum == NPY_DOUBLE) data[stage->output] = (char *)&context->scalar_results[stage->output].d;
        else if (fact->typenum == NPY_INT) data[stage->output] = (char *)&context->scalar_results[stage->output].i32;
        else data[stage->output] = (char *)&context->scalar_results[stage->output].i64;
    }
    else {
        data[stage->output] = PyMem_Malloc(count ? count * width : width);
        if (!data[stage->output]) {
            PyErr_NoMemory();
            return PYJIT_RESULT_ERROR;
        }
        heap_owned[stage->output] = 1;
        crossjit_stats.internal_allocations++;
        crossjit_stats.internal_buffer_bytes += count ? count * width : width;
    }
    values[stage->output] = fact;
    if (numpy_crossjit_is_reduction(stage->semantic_op)) {
        const NumpyCrossJitArrayFact *in = values[stage->left];
        int is_sum = (stage->semantic_op == NUMPY_CROSSJIT_ADD_REDUCE ||
                      stage->semantic_op == NUMPY_CROSSJIT_SUM);
        if (!numpy_crossjit_fast_reduce(
                in, data[stage->left], fact, data[stage->output],
                stage->axis_count, stage->axes, stage->keepdims, is_sum)) {
            PyArrayObject *iv = (PyArrayObject *)PyArray_New(
                &PyArray_Type, in->ndim, in->dimensions, in->typenum,
                in->strides, data[stage->left], 0, NPY_ARRAY_ALIGNED, NULL);
            if (!iv) return PYJIT_RESULT_ERROR;
            crossjit_stats.internal_object_allocations++;
            PyArrayObject *ov = (PyArrayObject *)PyArray_New(
                &PyArray_Type, fact->ndim, fact->dimensions, fact->typenum,
                fact->strides, data[stage->output], 0,
                NPY_ARRAY_ALIGNED | NPY_ARRAY_WRITEABLE, NULL);
            if (!ov) { Py_DECREF(iv); return PYJIT_RESULT_ERROR; }
            crossjit_stats.internal_object_allocations++;
            PyUFuncObject *ufunc = (PyUFuncObject *)(is_sum ? crossjit_state.add : crossjit_state.maximum);
            PyArrayObject *reduced = numpy_crossjit_reduce_no_callbacks(
                ufunc, iv, ov, stage->axis_count, stage->axes, stage->keepdims);
            Py_DECREF(iv);
            Py_DECREF(ov);
            if (!reduced) return PYJIT_RESULT_ERROR;
            Py_DECREF(reduced);
        }
    }
    else if (stage->unary_entry) {
        PyUFuncObject *ufunc = (PyUFuncObject *)(
            stage->semantic_op == NUMPY_CROSSJIT_SQRT ? crossjit_state.sqrt :
            stage->semantic_op == NUMPY_CROSSJIT_EXP ? crossjit_state.exp :
            crossjit_state.tanh);
        if (ufunc->functions[stage->unary_index] != stage->unary_entry ||
            ufunc->data[stage->unary_index] != NULL) {
            return PYJIT_RESULT_MISS;
        }
        const NumpyCrossJitArrayFact *in = values[stage->left];
        char *args[2] = { data[stage->left], data[stage->output] };
        npy_intp dims[1] = { count };
        npy_intp steps[2] = {
            in->ndim == 0 ? 0 : (in->ndim == 1 ? in->strides[0] : (npy_intp)width),
            (npy_intp)width,
        };
        stage->unary_entry(args, dims, steps, NULL);
    }
    else if (stage->semantic_op == NUMPY_CROSSJIT_MATMUL ||
             stage->semantic_op == NUMPY_CROSSJIT_DOT ||
             stage->semantic_op == NUMPY_CROSSJIT_DOT_PUBLIC) {
        numpy_crossjit_stage_matmul(values[stage->left], values[stage->right], fact,
            data[stage->left], data[stage->right], data[stage->output]);
        if (PyErr_Occurred()) return PYJIT_RESULT_ERROR;
    }
    else {
        CjKernelNode node = { 0, 0, 1, 2 };
        if (stage->semantic_op == NUMPY_CROSSJIT_ADD_OUTER) node.op = CJ_OP_ADD;
        else if (stage->semantic_op == NUMPY_CROSSJIT_MINIMUM) node.op = CJ_OP_MINIMUM;
        else if (stage->semantic_op == NUMPY_CROSSJIT_MAXIMUM) node.op = CJ_OP_MAXIMUM;
        else if (!numpy_crossjit_kernel_op(stage->semantic_op + 1, fact->typenum, &node.op)) {
            return PYJIT_RESULT_MISS;
        }
        const void *args[2] = { data[stage->left], data[stage->right] };
        npy_intp strides[CJ_MAX_INPUTS][NPY_MAXDIMS] = {{0}};
        for (int role = 0; role < 2; role++) {
            const NumpyCrossJitArrayFact *in = values[role ? stage->right : stage->left];
            if (stage->semantic_op == NUMPY_CROSSJIT_ADD_OUTER) {
                int start = role ? values[stage->left]->ndim : 0;
                memcpy(strides[role] + start, in->strides, in->ndim * sizeof(npy_intp));
            }
            else {
                int lead = fact->ndim - in->ndim;
                for (int axis = 0; axis < in->ndim; axis++) {
                    strides[role][lead + axis] = in->dimensions[axis] == 1 ? 0 : in->strides[axis];
                }
            }
        }
        if (stage->loop.entry) {
            if (!numpy_crossjit_native_loop(&stage->loop, &node, args, strides,
                    fact->ndim, fact->dimensions, data[stage->output], count, width)) {
                return PYJIT_RESULT_MISS;
            }
        }
        else {
            npy_intp elem_bytes = 0;
            int dk = cj_typenum_to_dtype_kind(fact->typenum, &elem_bytes);
            if (dk < 0) {
                return PYJIT_RESULT_MISS;
            }
            intptr_t out_strides[NPY_MAXDIMS] = {0};
            intptr_t st = (intptr_t)elem_bytes;
            for (int ax = fact->ndim - 1; ax >= 0; ax--) {
                out_strides[ax] = st;
                st *= (intptr_t)fact->dimensions[ax];
            }
            CjKernelExecCtx sctx = {
                .nodes = &node, .node_count = 1, .input_count = 2,
                .output_slot = 2, .dtype_kind = (uint8_t)dk,
                .elem_bytes = (intptr_t)elem_bytes,
                .inputs = args,
                .input_strides = (const intptr_t *)&strides[0][0],
                .stride_row_len = NPY_MAXDIMS,
                .ndim = (uint8_t)fact->ndim,
                .dimensions = (const intptr_t *)fact->dimensions,
                .out = data[stage->output],
                .out_strides = out_strides,
                .size = (intptr_t)count,
            };
            if (!cj_kernel_exec_tiera_simd(&sctx)) {
                return PYJIT_RESULT_MISS;
            }
        }
    }
    /* FPE is checked per original operation; original execution reports once. */
    if (npy_get_floatstatus_barrier(&context->barrier)) {
        return PYJIT_RESULT_MISS;
    }
    return PYJIT_RESULT_HIT;
}

static void
numpy_crossjit_release_stage_values(NumpyCrossJitStageContext *context, uint64_t mask)
{
    while (mask) {
        uint8_t slot = (uint8_t)__builtin_ctz(mask);
        mask &= mask - 1;
        if (context->heap_owned[slot]) {
            PyMem_Free(context->data[slot]);
            context->heap_owned[slot] = 0;
            context->data[slot] = NULL;
        }
    }
}

#if defined(HAVE_CBLAS)
static inline int
numpy_cj_cblas_layout_2d(const NumpyCrossJitArrayFact *f, npy_intp itemsize,
                         enum CBLAS_TRANSPOSE *trans_out, CBLAS_INT *ld_out)
{
    if (f->ndim != 2) return 0;
    npy_intp m = f->dimensions[0], n = f->dimensions[1];
    npy_intp s0 = f->strides[0], s1 = f->strides[1];
    if (m <= 0 || n <= 0) return 0;
    if ((s1 == itemsize || n == 1) && s0 >= n * itemsize && (s0 % itemsize) == 0) {
        npy_intp ld = s0 / itemsize;
        if (ld < n) ld = n;
        *trans_out = CblasNoTrans;
        *ld_out = (CBLAS_INT)ld;
        return 1;
    }
    if ((s0 == itemsize || m == 1) && s1 >= m * itemsize && (s1 % itemsize) == 0) {
        npy_intp ld = s1 / itemsize;
        if (ld < m) ld = m;
        *trans_out = CblasTrans;
        *ld_out = (CBLAS_INT)ld;
        return 1;
    }
    return 0;
}

static inline int
numpy_cj_copy_array_data(const NumpyCrossJitArrayFact *src_f, const char *src_p,
                         const NumpyCrossJitArrayFact *dst_f, char *dst_p,
                         npy_intp itemsize)
{
    if (src_p == dst_p) return 1;
    if (src_f->ndim != dst_f->ndim) return 0;
    npy_intp total = 1;
    for (uint8_t d = 0; d < dst_f->ndim; d++) {
        if (src_f->dimensions[d] != dst_f->dimensions[d]) return 0;
        total *= dst_f->dimensions[d];
    }
    if (total == 0) return 1;
    if (src_f->c_contiguous && dst_f->c_contiguous) {
        memcpy(dst_p, src_p, (size_t)total * (size_t)itemsize);
        return 1;
    }
    if (dst_f->ndim == 1) {
        npy_intp ss = src_f->strides[0], ds = dst_f->strides[0];
        for (npy_intp i = 0; i < total; i++) {
            memcpy(dst_p + i * ds, src_p + i * ss, (size_t)itemsize);
        }
        return 1;
    }
    if (dst_f->ndim == 2) {
        npy_intp m = dst_f->dimensions[0], n = dst_f->dimensions[1];
        npy_intp ss0 = src_f->strides[0], ss1 = src_f->strides[1];
        npy_intp ds0 = dst_f->strides[0], ds1 = dst_f->strides[1];
        for (npy_intp i = 0; i < m; i++) {
            const char *sr = src_p + i * ss0;
            char *dr = dst_p + i * ds0;
            if (ss1 == itemsize && ds1 == itemsize) {
                memcpy(dr, sr, (size_t)n * (size_t)itemsize);
            }
            else {
                for (npy_intp j = 0; j < n; j++) {
                    memcpy(dr + j * ds1, sr + j * ss1, (size_t)itemsize);
                }
            }
        }
        return 1;
    }
    return 0;
}

/* Direct standard-BLAS contraction kernel:
 *   out = alpha * (lhs @ rhs) + beta * accum
 * Supports 2D@2D (GEMM), 2D@1D & 1D@2D (GEMV), 1D@1D (DOT).
 * Returns 1 if executed via CBLAS, 0 to fall back. */
static int
numpy_cj_exec_contraction_cblas(
    const NumpyCrossJitArrayFact *lhs_f, const char *lhs_p,
    const NumpyCrossJitArrayFact *rhs_f, const char *rhs_p,
    const NumpyCrossJitArrayFact *out_f, char *out_p,
    const NumpyCrossJitArrayFact *acc_f, const char *acc_p,
    double alpha, double beta)
{
    int typenum = out_f->typenum;
    if (typenum != NPY_DOUBLE && typenum != NPY_FLOAT) return 0;
    npy_intp itemsize = (typenum == NPY_DOUBLE) ? (npy_intp)sizeof(double) : (npy_intp)sizeof(float);

    /* Case 1: 2D @ 2D -> 2D (cblas_dgemm / cblas_sgemm) */
    if (lhs_f->ndim == 2 && rhs_f->ndim == 2 && out_f->ndim == 2) {
        npy_intp M = lhs_f->dimensions[0];
        npy_intp K = lhs_f->dimensions[1];
        npy_intp N = rhs_f->dimensions[1];
        if (M == 0 || N == 0) return 1;
        if (K == 0) {
            if (acc_f != NULL && acc_p != NULL && beta != 0.0) {
                if (!numpy_cj_copy_array_data(acc_f, acc_p, out_f, out_p, itemsize)) return 0;
                if (beta != 1.0 && out_f->c_contiguous) {
                    npy_intp tot = M * N;
                    if (typenum == NPY_DOUBLE) {
                        double *dp = (double *)out_p;
                        for (npy_intp i = 0; i < tot; i++) dp[i] *= beta;
                    }
                    else {
                        float *fp = (float *)out_p;
                        float bf = (float)beta;
                        for (npy_intp i = 0; i < tot; i++) fp[i] *= bf;
                    }
                }
                else if (beta != 1.0) return 0;
            }
            else if (out_f->c_contiguous) {
                memset(out_p, 0, (size_t)(M * N) * (size_t)itemsize);
            }
            else return 0;
            return 1;
        }
        enum CBLAS_TRANSPOSE transA, transB, transC;
        CBLAS_INT lda, ldb, ldc;
        if (!numpy_cj_cblas_layout_2d(lhs_f, itemsize, &transA, &lda) ||
            !numpy_cj_cblas_layout_2d(rhs_f, itemsize, &transB, &ldb) ||
            !numpy_cj_cblas_layout_2d(out_f, itemsize, &transC, &ldc) ||
            transC != CblasNoTrans) {
            return 0;
        }
        if (acc_f != NULL && acc_p != NULL) {
            if (!numpy_cj_copy_array_data(acc_f, acc_p, out_f, out_p, itemsize)) {
                return 0;
            }
        }
        if (typenum == NPY_DOUBLE) {
            CBLAS_FUNC(cblas_dgemm)(
                CblasRowMajor, transA, transB,
                (CBLAS_INT)M, (CBLAS_INT)N, (CBLAS_INT)K,
                alpha, (const double *)lhs_p, lda,
                (const double *)rhs_p, ldb,
                beta, (double *)out_p, ldc);
        }
        else {
            CBLAS_FUNC(cblas_sgemm)(
                CblasRowMajor, transA, transB,
                (CBLAS_INT)M, (CBLAS_INT)N, (CBLAS_INT)K,
                (float)alpha, (const float *)lhs_p, lda,
                (const float *)rhs_p, ldb,
                (float)beta, (float *)out_p, ldc);
        }
        return 1;
    }

    /* Case 2: 2D @ 1D -> 1D (cblas_dgemv / cblas_sgemv) */
    if (lhs_f->ndim == 2 && rhs_f->ndim == 1 && out_f->ndim == 1) {
        npy_intp M = lhs_f->dimensions[0];
        npy_intp K = lhs_f->dimensions[1];
        if (M == 0) return 1;
        if (K == 0) return 0;
        enum CBLAS_TRANSPOSE transA;
        CBLAS_INT lda;
        if (!numpy_cj_cblas_layout_2d(lhs_f, itemsize, &transA, &lda)) return 0;
        npy_intp sx = rhs_f->strides[0], sy = out_f->strides[0];
        if (sx <= 0 || (sx % itemsize) != 0 || sy <= 0 || (sy % itemsize) != 0) return 0;
        CBLAS_INT incx = (CBLAS_INT)(sx / itemsize);
        CBLAS_INT incy = (CBLAS_INT)(sy / itemsize);
        if (acc_f != NULL && acc_p != NULL) {
            if (!numpy_cj_copy_array_data(acc_f, acc_p, out_f, out_p, itemsize)) return 0;
        }
        enum CBLAS_ORDER order = (transA == CblasNoTrans) ? CblasRowMajor : CblasColMajor;
        if (typenum == NPY_DOUBLE) {
            CBLAS_FUNC(cblas_dgemv)(
                order, CblasNoTrans, (CBLAS_INT)M, (CBLAS_INT)K,
                alpha, (const double *)lhs_p, lda,
                (const double *)rhs_p, incx,
                beta, (double *)out_p, incy);
        }
        else {
            CBLAS_FUNC(cblas_sgemv)(
                order, CblasNoTrans, (CBLAS_INT)M, (CBLAS_INT)K,
                (float)alpha, (const float *)lhs_p, lda,
                (const float *)rhs_p, incx,
                (float)beta, (float *)out_p, incy);
        }
        return 1;
    }

    /* Case 3: 1D @ 2D -> 1D (x @ B = B^T @ x via cblas_dgemv / cblas_sgemv) */
    if (lhs_f->ndim == 1 && rhs_f->ndim == 2 && out_f->ndim == 1) {
        npy_intp K = rhs_f->dimensions[0];
        npy_intp N = rhs_f->dimensions[1];
        if (N == 0) return 1;
        if (K == 0) return 0;
        enum CBLAS_TRANSPOSE transB;
        CBLAS_INT ldb;
        if (!numpy_cj_cblas_layout_2d(rhs_f, itemsize, &transB, &ldb)) return 0;
        npy_intp sx = lhs_f->strides[0], sy = out_f->strides[0];
        if (sx <= 0 || (sx % itemsize) != 0 || sy <= 0 || (sy % itemsize) != 0) return 0;
        CBLAS_INT incx = (CBLAS_INT)(sx / itemsize);
        CBLAS_INT incy = (CBLAS_INT)(sy / itemsize);
        if (acc_f != NULL && acc_p != NULL) {
            if (!numpy_cj_copy_array_data(acc_f, acc_p, out_f, out_p, itemsize)) return 0;
        }
        enum CBLAS_ORDER order = (transB == CblasNoTrans) ? CblasRowMajor : CblasColMajor;
        if (typenum == NPY_DOUBLE) {
            CBLAS_FUNC(cblas_dgemv)(
                order, CblasTrans, (CBLAS_INT)K, (CBLAS_INT)N,
                alpha, (const double *)rhs_p, ldb,
                (const double *)lhs_p, incx,
                beta, (double *)out_p, incy);
        }
        else {
            CBLAS_FUNC(cblas_sgemv)(
                order, CblasTrans, (CBLAS_INT)K, (CBLAS_INT)N,
                (float)alpha, (const float *)rhs_p, ldb,
                (const float *)lhs_p, incx,
                (float)beta, (float *)out_p, incy);
        }
        return 1;
    }

    /* Case 4: 1D @ 1D -> scalar (cblas_ddot / cblas_sdot) */
    if (lhs_f->ndim == 1 && rhs_f->ndim == 1 && out_f->ndim == 0) {
        npy_intp K = lhs_f->dimensions[0];
        npy_intp sx = lhs_f->strides[0], sy = rhs_f->strides[0];
        if (K > 0 && (sx <= 0 || (sx % itemsize) != 0 || sy <= 0 || (sy % itemsize) != 0)) {
            return 0;
        }
        CBLAS_INT incx = K > 0 ? (CBLAS_INT)(sx / itemsize) : 1;
        CBLAS_INT incy = K > 0 ? (CBLAS_INT)(sy / itemsize) : 1;
        if (typenum == NPY_DOUBLE) {
            double d = K > 0 ? CBLAS_FUNC(cblas_ddot)((CBLAS_INT)K, (const double *)lhs_p, incx,
                                                      (const double *)rhs_p, incy) : 0.0;
            d *= alpha;
            if (acc_f != NULL && acc_p != NULL) {
                d += beta * (*(const double *)acc_p);
            }
            *(double *)out_p = d;
        }
        else {
            float d = K > 0 ? CBLAS_FUNC(cblas_sdot)((CBLAS_INT)K, (const float *)lhs_p, incx,
                                                     (const float *)rhs_p, incy) : 0.0f;
            d *= (float)alpha;
            if (acc_f != NULL && acc_p != NULL) {
                d += (float)beta * (*(const float *)acc_p);
            }
            *(float *)out_p = d;
        }
        return 1;
    }

    /* Case 5: Batched C-contiguous N-D (*batch, M, K) @ (K, N) -> (*batch, M, N)
     * Collapsed into a single cblas_dgemm / cblas_sgemm (e.g. doitgen). */
    if (lhs_f->ndim >= 3 && rhs_f->ndim == 2 && out_f->ndim == lhs_f->ndim &&
        lhs_f->c_contiguous && out_f->c_contiguous) {
        npy_intp K = lhs_f->dimensions[lhs_f->ndim - 1];
        npy_intp N = rhs_f->dimensions[1];
        npy_intp total_M = 1;
        for (int d = 0; d < lhs_f->ndim - 1; d++) {
            total_M *= lhs_f->dimensions[d];
        }
        if (total_M == 0 || N == 0) return 1;
        if (K == 0) return 0;
        enum CBLAS_TRANSPOSE transB;
        CBLAS_INT ldb;
        if (!numpy_cj_cblas_layout_2d(rhs_f, itemsize, &transB, &ldb)) return 0;
        if (acc_f != NULL && acc_p != NULL) {
            if (!numpy_cj_copy_array_data(acc_f, acc_p, out_f, out_p, itemsize)) return 0;
        }
        if (typenum == NPY_DOUBLE) {
            CBLAS_FUNC(cblas_dgemm)(
                CblasRowMajor, CblasNoTrans, transB,
                (CBLAS_INT)total_M, (CBLAS_INT)N, (CBLAS_INT)K,
                alpha, (const double *)lhs_p, (CBLAS_INT)K,
                (const double *)rhs_p, ldb,
                beta, (double *)out_p, (CBLAS_INT)N);
        }
        else {
            CBLAS_FUNC(cblas_sgemm)(
                CblasRowMajor, CblasNoTrans, transB,
                (CBLAS_INT)total_M, (CBLAS_INT)N, (CBLAS_INT)K,
                (float)alpha, (const float *)lhs_p, (CBLAS_INT)K,
                (const float *)rhs_p, ldb,
                (float)beta, (float *)out_p, (CBLAS_INT)N);
        }
        return 1;
    }
    return 0;
}

static int
numpy_cj_exec_outer_cblas(
    const NumpyCrossJitArrayFact *lhs_f, const char *lhs_p,
    const NumpyCrossJitArrayFact *rhs_f, const char *rhs_p,
    const NumpyCrossJitArrayFact *out_f, char *out_p,
    const NumpyCrossJitArrayFact *acc_f, const char *acc_p,
    double alpha, double beta)
{
    int typenum = out_f->typenum;
    if ((typenum != NPY_DOUBLE && typenum != NPY_FLOAT) ||
        lhs_f->ndim != 1 || rhs_f->ndim != 1 || out_f->ndim != 2) {
        return 0;
    }
    npy_intp itemsize = (typenum == NPY_DOUBLE) ? (npy_intp)sizeof(double) : (npy_intp)sizeof(float);
    npy_intp M = lhs_f->dimensions[0];
    npy_intp N = rhs_f->dimensions[0];
    if (M == 0 || N == 0) return 1;
    npy_intp sx = lhs_f->strides[0], sy = rhs_f->strides[0];
    if (sx <= 0 || (sx % itemsize) != 0 || sy <= 0 || (sy % itemsize) != 0) return 0;
    enum CBLAS_TRANSPOSE transC;
    CBLAS_INT ldc;
    if (!numpy_cj_cblas_layout_2d(out_f, itemsize, &transC, &ldc) || transC != CblasNoTrans) {
        return 0;
    }
    CBLAS_INT incx = (CBLAS_INT)(sx / itemsize);
    CBLAS_INT incy = (CBLAS_INT)(sy / itemsize);
    if (acc_f != NULL && acc_p != NULL && beta == 1.0) {
        if (!numpy_cj_copy_array_data(acc_f, acc_p, out_f, out_p, itemsize)) return 0;
    }
    else if (acc_f == NULL && beta == 0.0) {
        if (!out_f->c_contiguous) return 0;
        memset(out_p, 0, (size_t)(M * N) * (size_t)itemsize);
    }
    else {
        return 0;
    }
    if (typenum == NPY_DOUBLE) {
        CBLAS_FUNC(cblas_dger)(
            CblasRowMajor, (CBLAS_INT)M, (CBLAS_INT)N,
            alpha, (const double *)lhs_p, incx,
            (const double *)rhs_p, incy,
            (double *)out_p, ldc);
    }
    else {
        CBLAS_FUNC(cblas_sger)(
            CblasRowMajor, (CBLAS_INT)M, (CBLAS_INT)N,
            (float)alpha, (const float *)lhs_p, incx,
            (const float *)rhs_p, incy,
            (float *)out_p, ldc);
    }
    return 1;
}
#endif /* HAVE_CBLAS */

#if defined(CJ_SIMD_NEON)
/* Fast, accurate (<1.5 ULP) NEON expf for non-positive inputs x <= 0 (e.g. softmax). */
static inline float32x4_t
cj_neon_expf_nonpos(float32x4_t x)
{
    const float32x4_t min_x   = vdupq_n_f32(-87.33654475f);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t c1      = vdupq_n_f32(1.0f);
    const float32x4_t c2      = vdupq_n_f32(0.5f);
    const float32x4_t c3      = vdupq_n_f32(0.1666666716337204f);
    const float32x4_t c4      = vdupq_n_f32(0.0416666679084301f);
    const float32x4_t c5      = vdupq_n_f32(0.008333333767950535f);
    const float32x4_t c6      = vdupq_n_f32(0.0013888889225199819f);

    uint32x4_t under = vcltq_f32(x, min_x);
    float32x4_t xc = vmaxq_f32(x, min_x);
    float32x4_t kf = vrndnq_f32(vmulq_f32(xc, inv_ln2));
    float32x4_t r  = vfmsq_f32(xc, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);

    float32x4_t p = vfmaq_f32(c5, c6, r);
    p = vfmaq_f32(c4, p, r);
    p = vfmaq_f32(c3, p, r);
    p = vfmaq_f32(c2, p, r);
    p = vfmaq_f32(c1, p, r);
    p = vfmaq_f32(c1, p, r);

    int32x4_t ki = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(kf), vdupq_n_s32(127)), 23);
    float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(ki));
    return vbslq_f32(under, vdupq_n_f32(0.0f), res);
}
#endif

/* Fast Last-Axis Row-wise Reduction + Elementwise Fusion (e.g. softmax).
 * Executes the entire pipeline row-by-row in L1 cache with zero full-array
 * intermediate allocations, using Apple Accelerate vvexpf/vvexp when available. */
static int
numpy_cj_try_exec_rowwise_reduction(
    struct PyJitExecPlan *plan,
    const NumpyCrossJitArrayFact *const *values,
    char *const *data,
    int typenum, npy_intp itemsize,
    PyArrayObject *ext_dst_arr, char *ext_dst_ptr,
    int ext_dst_ndim, const npy_intp *ext_dst_dims, const npy_intp *ext_dst_strides,
    PyArrayObject **final_output_out)
{
    const struct PyJitGuardPlan *guards = plan->guards;
    const CjHybridPlan *hybrid = plan->hybrid;
    if (plan->inplace_root || (typenum != NPY_FLOAT && typenum != NPY_DOUBLE)) {
        return 0;
    }
    int has_red = 0;
    int ref_in = -1;
    uint8_t ndim = 0;
    for (uint8_t i = 0; i < guards->input_count; i++) {
        if ((guards->scalar_mask & (1u << i)) || (guards->constant_mask & (1u << i))) continue;
        const NumpyCrossJitArrayFact *f = values[i];
        if (!f || !f->c_contiguous || f->ndim == 0) return 0;
        if (ref_in < 0) {
            ref_in = i;
            ndim = f->ndim;
        }
        else {
            if (f->ndim != ndim) return 0;
            for (uint8_t d = 0; d < ndim; d++) {
                if (f->dimensions[d] != values[ref_in]->dimensions[d]) return 0;
            }
        }
    }
    if (ref_in < 0 || ndim == 0) return 0;
    const NumpyCrossJitArrayFact *ref_f = values[ref_in];
    npy_intp K = ref_f->dimensions[ndim - 1];
    npy_intp total = (npy_intp)numpy_crossjit_domain_elements(ref_f);
    if (K <= 0 || total <= 0 || K > INT_MAX) return 0;
    npy_intp rows = total / K;

    /* Verify every stage is a last-axis keepdims=1 reduction or non-inplace EW stage. */
    uint8_t is_slot_scalar[CJ_MAX_SLOTS];
    memset(is_slot_scalar, 0, sizeof(is_slot_scalar));
    for (uint8_t i = 0; i < guards->input_count; i++) {
        if (guards->scalar_mask & (1u << i)) is_slot_scalar[i] = 1;
    }
    int row_buf_idx[CJ_MAX_SLOTS];
    for (int i = 0; i < CJ_MAX_SLOTS; i++) row_buf_idx[i] = -1;
    int num_row_bufs = 0;
    for (uint8_t s = 0; s < hybrid->stage_count; s++) {
        const CjHybridStage *st = &hybrid->stages[s];
        if (st->kind == CJ_STAGE_REDUCTION) {
            const NumpyCrossJitStage *meta = &plan->stages[st->u.native.orig_index];
            if (meta->axis_count != 1 || meta->axes[0] != ndim - 1 || !meta->keepdims) {
                return 0;
            }
            if (is_slot_scalar[st->u.native.left]) return 0;
            has_red = 1;
            is_slot_scalar[st->output_slot] = 1;
        }
        else if (st->kind == CJ_STAGE_FUSED_EW) {
            const CjFusedEwStage *ew = &st->u.ew;
            if (ew->is_inplace) return 0;
            int all_sc = 1;
            for (uint8_t k = 0; k < ew->input_count; k++) {
                if (!is_slot_scalar[ew->input_slots[k]]) all_sc = 0;
            }
            if (all_sc) return 0;
            for (uint8_t n = 0; n < ew->node_count; n++) {
                uint8_t op = ew->nodes[n].op;
                if (op > CJ_OP_TANH) return 0;
            }
            is_slot_scalar[st->output_slot] = 0;
            if (s + 1 < hybrid->stage_count) {
                row_buf_idx[st->output_slot] = num_row_bufs++;
            }
        }
        else {
            return 0;
        }
    }
    if (!has_red || is_slot_scalar[hybrid->output_slot]) return 0;

    /* Check destination buffer (either ext_dst_ptr if C-contiguous or fresh output array). */
    char *out_base = NULL;
    PyArrayObject *out_arr = NULL;
    if (ext_dst_ptr != NULL) {
        if (ext_dst_ndim != (int)ndim) return 0;
        for (int d = 0; d < ext_dst_ndim; d++) {
            if (ext_dst_dims[d] != ref_f->dimensions[d]) return 0;
        }
        if (!PyArray_IS_C_CONTIGUOUS(ext_dst_arr) || ext_dst_strides[ext_dst_ndim - 1] != itemsize) {
            return 0;
        }
        /* Reject if any input aliases ext_dst_ptr. */
        for (uint8_t i = 0; i < guards->input_count; i++) {
            if ((guards->scalar_mask & (1u << i)) || (guards->constant_mask & (1u << i))) continue;
            if (data[i] == ext_dst_ptr) return 0;
        }
        out_base = ext_dst_ptr;
    }
    else {
        out_arr = (PyArrayObject *)PyArray_SimpleNew(ndim, ref_f->dimensions, typenum);
        if (out_arr == NULL) return -1;
        out_base = PyArray_BYTES(out_arr);
        crossjit_stats.output_allocations++;
    }

    /* Allocate small L1-resident scratch buffers for intermediate row vectors + EW temps. */
    int max_ew_nodes = 0;
    for (uint8_t s = 0; s < hybrid->stage_count; s++) {
        if (hybrid->stages[s].kind == CJ_STAGE_FUSED_EW &&
            hybrid->stages[s].u.ew.node_count > max_ew_nodes) {
            max_ew_nodes = hybrid->stages[s].u.ew.node_count;
        }
    }
    int total_bufs = num_row_bufs + max_ew_nodes;
    size_t scratch_bytes = (size_t)(total_bufs > 0 ? total_bufs : 1) * (size_t)K * (size_t)itemsize;
    char stack_scratch[16384];
    char *scratch = (scratch_bytes <= sizeof(stack_scratch)) ? stack_scratch : (char *)PyMem_Malloc(scratch_bytes);
    if (scratch == NULL) {
        Py_XDECREF(out_arr);
        PyErr_NoMemory();
        return -1;
    }

    /* Fast L1-batched specialization for canonical softmax-like rowwise pipelines
     * (and general rowwise pipelines): batch up to 4096 elements per vvexpf/vvexp
     * call to amortize Accelerate dispatch overhead while staying in L1 cache. */
    if (typenum == NPY_FLOAT && hybrid->stage_count == 4 &&
        hybrid->stages[0].kind == CJ_STAGE_REDUCTION &&
        hybrid->stages[1].kind == CJ_STAGE_FUSED_EW &&
        hybrid->stages[2].kind == CJ_STAGE_REDUCTION &&
        hybrid->stages[3].kind == CJ_STAGE_FUSED_EW &&
        hybrid->stages[1].u.ew.node_count == 2 &&
        hybrid->stages[1].u.ew.nodes[0].op == CJ_OP_SUBTRACT &&
        hybrid->stages[1].u.ew.nodes[1].op == CJ_OP_EXP &&
        hybrid->stages[3].u.ew.node_count == 1 &&
        hybrid->stages[3].u.ew.nodes[0].op == CJ_OP_TRUE_DIVIDE) {
        const CjHybridStage *hs0 = &hybrid->stages[0];
        const CjHybridStage *hs1 = &hybrid->stages[1];
        const CjHybridStage *hs2 = &hybrid->stages[2];
        const CjHybridStage *hs3 = &hybrid->stages[3];
        const NumpyCrossJitStage *m0 = &plan->stages[hs0->u.native.orig_index];
        const NumpyCrossJitStage *m2 = &plan->stages[hs2->u.native.orig_index];
        int s0_is_max = (m0->semantic_op == NUMPY_CROSSJIT_MAX ||
                         m0->semantic_op == NUMPY_CROSSJIT_AMAX ||
                         m0->semantic_op == NUMPY_CROSSJIT_MAXIMUM_REDUCE);
        int s2_is_sum = (m2->semantic_op == NUMPY_CROSSJIT_ADD_REDUCE ||
                         m2->semantic_op == NUMPY_CROSSJIT_SUM);
        const CjFusedEwStage *ew1 = &hs1->u.ew;
        const CjFusedEwStage *ew3 = &hs3->u.ew;
        const CjKernelNode *sub_n = &ew1->nodes[0];
        const CjKernelNode *exp_n = &ew1->nodes[1];
        const CjKernelNode *div_n = &ew3->nodes[0];
        int edges_ok =
            s0_is_max && s2_is_sum &&
            hs0->u.native.left == (uint8_t)ref_in &&
            sub_n->left < ew1->input_count &&
            sub_n->right < ew1->input_count &&
            ew1->input_slots[sub_n->left] == (uint8_t)ref_in &&
            ew1->input_slots[sub_n->right] == hs0->output_slot &&
            exp_n->left == sub_n->output &&
            ew1->output_slot == exp_n->output &&
            hs2->u.native.left == hs1->output_slot &&
            div_n->left < ew3->input_count &&
            div_n->right < ew3->input_count &&
            ew3->input_slots[div_n->left] == hs1->output_slot &&
            ew3->input_slots[div_n->right] == hs2->output_slot &&
            ew3->output_slot == div_n->output &&
            hs3->output_slot == hybrid->output_slot;
        if (edges_ok) {
            crossjit_stats.v4_softmax_exec_hit++;
            const float *x_base = (const float *)data[ref_in];
            float *y_base = (float *)out_base;
            for (npy_intp r = 0; r < rows; r++) {
                const float *xr = x_base + r * K;
                float *yr = y_base + r * K;
                float mx = xr[0];
                npy_intp k = 0;
#if defined(CJ_SIMD_NEON)
                if (K >= 4) {
                    float32x4_t vmx = vld1q_f32(xr);
                    for (k = 4; k + 4 <= K; k += 4) {
                        vmx = vmaxq_f32(vmx, vld1q_f32(xr + k));
                    }
                    mx = vmaxvq_f32(vmx);
                }
#endif
                for (; k < K; k++) {
                    float v = xr[k];
                    if (v > mx || isnan(v)) mx = v;
                }
                if (!isfinite(mx)) {
                    float sum = 0.0f;
                    for (k = 0; k < K; k++) {
                        float ev = expf(xr[k] - mx);
                        yr[k] = ev;
                        sum += ev;
                    }
                    for (k = 0; k < K; k++) yr[k] /= sum;
                    continue;
                }
                /* Pass 2: fused sub + NEON expf + sum in a single L1 pass */
                float sum = 0.0f;
                k = 0;
#if defined(CJ_SIMD_NEON)
                float32x4_t vmx_b = vdupq_n_f32(mx);
                float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
                float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
                for (; k + 16 <= K; k += 16) {
                    float32x4_t e0 = cj_neon_expf_nonpos(vsubq_f32(vld1q_f32(xr + k),      vmx_b));
                    float32x4_t e1 = cj_neon_expf_nonpos(vsubq_f32(vld1q_f32(xr + k + 4),  vmx_b));
                    float32x4_t e2 = cj_neon_expf_nonpos(vsubq_f32(vld1q_f32(xr + k + 8),  vmx_b));
                    float32x4_t e3 = cj_neon_expf_nonpos(vsubq_f32(vld1q_f32(xr + k + 12), vmx_b));
                    vst1q_f32(yr + k,      e0);
                    vst1q_f32(yr + k + 4,  e1);
                    vst1q_f32(yr + k + 8,  e2);
                    vst1q_f32(yr + k + 12, e3);
                    s0 = vaddq_f32(s0, e0);
                    s1 = vaddq_f32(s1, e1);
                    s2 = vaddq_f32(s2, e2);
                    s3 = vaddq_f32(s3, e3);
                }
                for (; k + 4 <= K; k += 4) {
                    float32x4_t e0 = cj_neon_expf_nonpos(vsubq_f32(vld1q_f32(xr + k), vmx_b));
                    vst1q_f32(yr + k, e0);
                    s0 = vaddq_f32(s0, e0);
                }
                sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#endif
                for (; k < K; k++) {
                    float ev = expf(xr[k] - mx);
                    yr[k] = ev;
                    sum += ev;
                }
                /* Pass 3: normalize in-place while row is still hot in L1 */
                float inv_s = 1.0f / sum;
                k = 0;
#if defined(CJ_SIMD_NEON)
                float32x4_t vinv = vdupq_n_f32(inv_s);
                for (; k + 16 <= K; k += 16) {
                    vst1q_f32(yr + k,      vmulq_f32(vld1q_f32(yr + k),      vinv));
                    vst1q_f32(yr + k + 4,  vmulq_f32(vld1q_f32(yr + k + 4),  vinv));
                    vst1q_f32(yr + k + 8,  vmulq_f32(vld1q_f32(yr + k + 8),  vinv));
                    vst1q_f32(yr + k + 12, vmulq_f32(vld1q_f32(yr + k + 12), vinv));
                }
                for (; k + 4 <= K; k += 4) {
                    vst1q_f32(yr + k, vmulq_f32(vld1q_f32(yr + k), vinv));
                }
#endif
                for (; k < K; k++) yr[k] *= inv_s;
            }
            if (scratch != stack_scratch) PyMem_Free(scratch);
            *final_output_out = out_arr;
            return 1;
        }
    }

    int k_int = (int)K;
    if (typenum == NPY_FLOAT) {
        float *row_ptrs[CJ_MAX_SLOTS];
        float row_scalars[CJ_MAX_SLOTS];
        for (uint8_t i = 0; i < guards->input_count; i++) {
            if (guards->scalar_mask & (1u << i)) {
                row_scalars[i] = *(const float *)data[i];
                row_ptrs[i] = &row_scalars[i];
            }
        }
        for (uint8_t s = 0; s < hybrid->stage_count; s++) {
            uint8_t os = hybrid->stages[s].output_slot;
            if (is_slot_scalar[os]) {
                row_ptrs[os] = &row_scalars[os];
            }
            else if (row_buf_idx[os] >= 0) {
                row_ptrs[os] = (float *)(scratch + (size_t)row_buf_idx[os] * (size_t)K * sizeof(float));
            }
        }
        float *ew_tmp_base = (float *)(scratch + (size_t)num_row_bufs * (size_t)K * sizeof(float));

        for (npy_intp r = 0; r < rows; r++) {
            for (uint8_t i = 0; i < guards->input_count; i++) {
                if (!(guards->scalar_mask & (1u << i)) && !(guards->constant_mask & (1u << i))) {
                    row_ptrs[i] = ((float *)data[i]) + r * K;
                }
            }
            row_ptrs[hybrid->output_slot] = ((float *)out_base) + r * K;

            for (uint8_t s = 0; s < hybrid->stage_count; s++) {
                const CjHybridStage *st = &hybrid->stages[s];
                uint8_t os = st->output_slot;
                if (st->kind == CJ_STAGE_REDUCTION) {
                    const NumpyCrossJitStage *meta = &plan->stages[st->u.native.orig_index];
                    const float *src = row_ptrs[st->u.native.left];
                    int is_sum = (meta->semantic_op == NUMPY_CROSSJIT_ADD_REDUCE ||
                                  meta->semantic_op == NUMPY_CROSSJIT_SUM);
                    if (is_sum) {
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                        npy_intp k = 0;
                        for (; k + 4 <= K; k += 4) {
                            acc0 += src[k]; acc1 += src[k + 1];
                            acc2 += src[k + 2]; acc3 += src[k + 3];
                        }
                        float acc = (acc0 + acc1) + (acc2 + acc3);
                        for (; k < K; k++) acc += src[k];
                        row_scalars[os] = acc;
                    }
                    else {
                        float mx = src[0];
                        for (npy_intp k = 1; k < K; k++) {
                            float v = src[k];
                            if (v > mx || isnan(v)) mx = v;
                        }
                        row_scalars[os] = mx;
                    }
                }
                else {
                    const CjFusedEwStage *ew = &st->u.ew;
                    const float *lptrs[CJ_MAX_SLOTS];
                    uint8_t lsc[CJ_MAX_SLOTS];
                    for (uint8_t k = 0; k < ew->input_count; k++) {
                        uint8_t gs = ew->input_slots[k];
                        lptrs[k] = row_ptrs[gs];
                        lsc[k] = is_slot_scalar[gs];
                    }
                    for (uint8_t n = 0; n < ew->node_count; n++) {
                        const CjKernelNode *nd = &ew->nodes[n];
                        float *dst = (nd->output == ew->output_slot) ? row_ptrs[os] : (ew_tmp_base + (size_t)n * (size_t)K);
                        const float *lp = lptrs[nd->left];
                        const float *rp = lptrs[nd->right];
                        int ls = lsc[nd->left], rs = lsc[nd->right];
#ifdef __APPLE__
                        if (nd->op == CJ_OP_EXP && !ls) {
                            vvexpf(dst, lp, &k_int);
                        }
                        else
#endif
                        {
                            cj_simd_tile_op_f32(nd->op, lp, ls, rp, rs, dst, K);
                        }
                        lptrs[nd->output] = dst;
                        lsc[nd->output] = 0;
                    }
                }
            }
        }
    }
    else {
        double *row_ptrs[CJ_MAX_SLOTS];
        double row_scalars[CJ_MAX_SLOTS];
        for (uint8_t i = 0; i < guards->input_count; i++) {
            if (guards->scalar_mask & (1u << i)) {
                row_scalars[i] = *(const double *)data[i];
                row_ptrs[i] = &row_scalars[i];
            }
        }
        for (uint8_t s = 0; s < hybrid->stage_count; s++) {
            uint8_t os = hybrid->stages[s].output_slot;
            if (is_slot_scalar[os]) {
                row_ptrs[os] = &row_scalars[os];
            }
            else if (row_buf_idx[os] >= 0) {
                row_ptrs[os] = (double *)(scratch + (size_t)row_buf_idx[os] * (size_t)K * sizeof(double));
            }
        }
        double *ew_tmp_base = (double *)(scratch + (size_t)num_row_bufs * (size_t)K * sizeof(double));

        for (npy_intp r = 0; r < rows; r++) {
            for (uint8_t i = 0; i < guards->input_count; i++) {
                if (!(guards->scalar_mask & (1u << i)) && !(guards->constant_mask & (1u << i))) {
                    row_ptrs[i] = ((double *)data[i]) + r * K;
                }
            }
            row_ptrs[hybrid->output_slot] = ((double *)out_base) + r * K;

            for (uint8_t s = 0; s < hybrid->stage_count; s++) {
                const CjHybridStage *st = &hybrid->stages[s];
                uint8_t os = st->output_slot;
                if (st->kind == CJ_STAGE_REDUCTION) {
                    const NumpyCrossJitStage *meta = &plan->stages[st->u.native.orig_index];
                    const double *src = row_ptrs[st->u.native.left];
                    int is_sum = (meta->semantic_op == NUMPY_CROSSJIT_ADD_REDUCE ||
                                  meta->semantic_op == NUMPY_CROSSJIT_SUM);
                    if (is_sum) {
                        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
                        npy_intp k = 0;
                        for (; k + 4 <= K; k += 4) {
                            acc0 += src[k]; acc1 += src[k + 1];
                            acc2 += src[k + 2]; acc3 += src[k + 3];
                        }
                        double acc = (acc0 + acc1) + (acc2 + acc3);
                        for (; k < K; k++) acc += src[k];
                        row_scalars[os] = acc;
                    }
                    else {
                        double mx = src[0];
                        for (npy_intp k = 1; k < K; k++) {
                            double v = src[k];
                            if (v > mx || isnan(v)) mx = v;
                        }
                        row_scalars[os] = mx;
                    }
                }
                else {
                    const CjFusedEwStage *ew = &st->u.ew;
                    const double *lptrs[CJ_MAX_SLOTS];
                    uint8_t lsc[CJ_MAX_SLOTS];
                    for (uint8_t k = 0; k < ew->input_count; k++) {
                        uint8_t gs = ew->input_slots[k];
                        lptrs[k] = row_ptrs[gs];
                        lsc[k] = is_slot_scalar[gs];
                    }
                    for (uint8_t n = 0; n < ew->node_count; n++) {
                        const CjKernelNode *nd = &ew->nodes[n];
                        double *dst = (nd->output == ew->output_slot) ? row_ptrs[os] : (ew_tmp_base + (size_t)n * (size_t)K);
                        const double *lp = lptrs[nd->left];
                        const double *rp = lptrs[nd->right];
                        int ls = lsc[nd->left], rs = lsc[nd->right];
#ifdef __APPLE__
                        if (nd->op == CJ_OP_EXP && !ls) {
                            vvexp(dst, lp, &k_int);
                        }
                        else
#endif
                        {
                            cj_simd_tile_op_f64(nd->op, lp, ls, rp, rs, dst, K);
                        }
                        lptrs[nd->output] = dst;
                        lsc[nd->output] = 0;
                    }
                }
            }
        }
    }

    if (scratch != stack_scratch) {
        PyMem_Free(scratch);
    }
    *final_output_out = out_arr;
    return 1;
}

/* Unified Hybrid Graph Executor (Phase 2 + Phase 3):
 * Runs CjHybridPlan stages (CJ_STAGE_FUSED_EW via CjDispatchTable Tier-A/Tier-B,
 * CJ_STAGE_CONTRACTION via direct CBLAS, CJ_STAGE_REDUCTION, CJ_STAGE_NATIVE_OP)
 * with zero-copy Store-Fusion, in-place accum, and dead-temp buffer reuse. */
static PyJitResult
numpy_crossjit_execute_hybrid_ex(
    struct PyJitExecPlan *plan,
    PyObject *const *inputs,
    PyObject **result,
    PyArrayObject *ext_dst_arr,
    char *ext_dst_ptr,
    int ext_dst_ndim,
    const npy_intp *ext_dst_dims,
    const npy_intp *ext_dst_strides,
    uint64_t started)
{
    const struct PyJitGuardPlan *guards = plan->guards;
    CjHybridPlan *hybrid = plan->hybrid;
    int typenum = guards->domain.typenum;
    npy_intp itemsize = 0;
    int dk = cj_typenum_to_dtype_kind(typenum, &itemsize);
    if (dk < 0) return PYJIT_RESULT_MISS;

    char *data[CJ_MAX_SLOTS];
    uint8_t heap_owned[CJ_MAX_SLOTS];
    NumpyCrossJitArrayFact rt_facts[CJ_MAX_SLOTS];
    const NumpyCrossJitArrayFact *values[CJ_MAX_SLOTS];
    memset(data, 0, sizeof(data));
    memset(heap_owned, 0, sizeof(heap_owned));
    memset(values, 0, sizeof(values));

    double scalars[CJ_MAX_INPUTS];
    float float_scalars[CJ_MAX_INPUTS];
    npy_int64 int_scalars[CJ_MAX_INPUTS];
    npy_int32 int32_scalars[CJ_MAX_INPUTS];
    double scalar_f64_vals[CJ_MAX_INPUTS];
    memset(scalar_f64_vals, 0, sizeof(scalar_f64_vals));

    PyArrayObject *final_output = NULL;
    PyJitResult status = PYJIT_RESULT_MISS;
    char fp_barrier;
    npy_clear_floatstatus_barrier(&fp_barrier);

    int errmask = 0;
    if (plan->inplace_root) {
        if (_get_bufsize_errmask(NULL, &errmask) < 0) {
            PyErr_Clear();
            return PYJIT_RESULT_MISS;
        }
        if ((errmask & ~0x249) != 0) {
            return PYJIT_RESULT_MISS;
        }
    }

    for (uint8_t i = 0; i < guards->input_count; i++) {
        values[i] = &guards->inputs[i];
        if (guards->constant_mask & (1u << i)) continue;
        if (guards->scalar_mask & (1u << i)) {
            if (typenum != NPY_FLOAT && typenum != NPY_DOUBLE) {
                npy_int64 v = (guards->numpy_int_scalar_mask & (1u << i)) ?
                    numpy_crossjit_int64_value(inputs[i]) : PyLong_AsLongLong(inputs[i]);
                if (PyErr_Occurred()) goto error;
                scalar_f64_vals[i] = (double)v;
                if (typenum == NPY_INT) { int32_scalars[i] = (npy_int32)v; data[i] = (char *)&int32_scalars[i]; }
                else { int_scalars[i] = v; data[i] = (char *)&int_scalars[i]; }
            }
            else {
                double v = (guards->numpy_int_scalar_mask & (1u << i)) ?
                    (double)numpy_crossjit_int64_value(inputs[i]) :
                    (guards->int_scalar_mask & (1u << i)) ?
                    PyLong_AsDouble(inputs[i]) :
                    ((guards->float_scalar_mask & (1u << i)) ?
                     (double)PyArrayScalar_VAL(inputs[i], Float) :
                     PyFloat_AS_DOUBLE(inputs[i]));
                if (PyErr_Occurred()) goto error;
                scalar_f64_vals[i] = v;
                if (typenum == NPY_FLOAT) { float_scalars[i] = (float)v; data[i] = (char *)&float_scalars[i]; }
                else { scalars[i] = v; data[i] = (char *)&scalars[i]; }
            }
        }
        else {
            PyArrayObject *arr = (PyArrayObject *)inputs[i];
            data[i] = PyArray_BYTES(arr);
            NumpyCrossJitArrayFact *rf = &rt_facts[i];
            rf->typenum = PyArray_TYPE(arr);
            rf->ndim = (uint8_t)PyArray_NDIM(arr);
            rf->c_contiguous = PyArray_IS_C_CONTIGUOUS(arr);
            rf->native_byteorder = 1;
            rf->aligned = 1;
            memcpy(rf->dimensions, PyArray_DIMS(arr), (size_t)rf->ndim * sizeof(npy_intp));
            memcpy(rf->strides, PyArray_STRIDES(arr), (size_t)rf->ndim * sizeof(npy_intp));
            values[i] = rf;
        }
    }

    int final_is_scalar = 0;
    int used_inplace_return = 0;
    PyObject *inplace_return_obj = NULL;

    /* Fast path: L1-tiled last-axis row-wise reduction + EW fusion (e.g. softmax). */
    {
        int rw = numpy_cj_try_exec_rowwise_reduction(
            plan, values, data, typenum, itemsize,
            ext_dst_arr, ext_dst_ptr, ext_dst_ndim, ext_dst_dims, ext_dst_strides,
            &final_output);
        if (rw < 0) goto error;
        if (rw > 0) {
            int fpe = npy_get_floatstatus_barrier(&fp_barrier);
            if (fpe != 0) {
                int em = 0;
                if (_get_bufsize_errmask(NULL, &em) < 0) {
                    PyErr_Clear();
                    Py_CLEAR(final_output);
                    goto done;
                }
                int active =
                    ((fpe & NPY_FPE_DIVIDEBYZERO) && ((em >> 0) & 0x7)) ||
                    ((fpe & NPY_FPE_OVERFLOW) && ((em >> 3) & 0x7)) ||
                    ((fpe & NPY_FPE_UNDERFLOW) && ((em >> 6) & 0x7)) ||
                    ((fpe & NPY_FPE_INVALID) && ((em >> 9) & 0x7));
                if (active) {
                    Py_CLEAR(final_output);
                    goto done;
                }
            }
            if (result != NULL) {
                *result = (PyObject *)final_output;
                final_output = NULL;
            }
            crossjit_stats.stage_exec_hit++;
            status = PYJIT_RESULT_HIT;
            goto done;
        }
    }

    for (uint8_t s = 0; s < hybrid->stage_count; s++) {
        CjHybridStage *st = &hybrid->stages[s];
        uint8_t out_slot = st->output_slot;
        int is_final = (s + 1 == hybrid->stage_count);
        NumpyCrossJitArrayFact *out_f = &rt_facts[out_slot];
        memset(out_f, 0, sizeof(*out_f));
        out_f->typenum = typenum;
        out_f->native_byteorder = 1;
        out_f->aligned = 1;

        if (st->kind == CJ_STAGE_FUSED_EW) {
            CjFusedEwStage *ew = &st->u.ew;
            uint8_t max_ndim = 0;
            for (uint8_t k = 0; k < ew->input_count; k++) {
                uint8_t gslot = ew->input_slots[k];
                if (values[gslot]->ndim > max_ndim) max_ndim = values[gslot]->ndim;
            }
            out_f->ndim = max_ndim;
            npy_intp total = 1;
            for (int ax = 0; ax < max_ndim; ax++) {
                npy_intp dim = 1;
                for (uint8_t k = 0; k < ew->input_count; k++) {
                    const NumpyCrossJitArrayFact *in_f = values[ew->input_slots[k]];
                    int ia = ax - (max_ndim - in_f->ndim);
                    if (ia >= 0) {
                        npy_intp d = in_f->dimensions[ia];
                        if (d != dim && d != 1 && dim != 1) goto done;
                        if (dim == 1) dim = d;
                    }
                }
                out_f->dimensions[ax] = dim;
                total *= dim;
            }
            if (!numpy_crossjit_stage_contiguous(out_f)) goto done;
            if (is_final && out_f->ndim == 0) final_is_scalar = 1;

            /* Select destination buffer (Store-Fusion > Inplace > Dead-Temp Reuse > Alloc). */
            int using_ext_dst = 0;
            if (is_final && ext_dst_ptr != NULL) {
                if (ext_dst_ndim != out_f->ndim) goto done;
                for (int d = 0; d < ext_dst_ndim; d++) {
                    if (ext_dst_dims[d] != out_f->dimensions[d]) goto done;
                }
                /* Check aliasing against all array live-ins of this stage. */
                int safe = 1;
                for (uint8_t k = 0; k < ew->input_count; k++) {
                    uint8_t gslot = ew->input_slots[k];
                    if (gslot < guards->input_count && !(guards->scalar_mask & (1u << gslot))) {
                        int rel = numpy_crossjit_store_alias_check(
                            ext_dst_ptr, ext_dst_ndim, ext_dst_dims, ext_dst_strides,
                            itemsize, (PyArrayObject *)inputs[gslot]);
                        if (rel == 0 || (rel == 2 && errmask != 0)) { safe = 0; break; }
                    }
                }
                if (!safe) goto done;
                data[out_slot] = ext_dst_ptr;
                for (int d = 0; d < ext_dst_ndim; d++) out_f->strides[d] = ext_dst_strides[d];
                out_f->c_contiguous = 0;
                using_ext_dst = 1;
            }
            else if (ew->is_inplace && ew->inplace_input_idx != CJ_SLOT_NONE) {
                uint8_t dst_gslot = ew->input_slots[ew->inplace_input_idx];
                if (dst_gslot >= guards->input_count || (guards->scalar_mask & (1u << dst_gslot))) goto done;
                PyArrayObject *darr = (PyArrayObject *)inputs[dst_gslot];
                if (!PyArray_ISWRITEABLE(darr)) goto done;
                if (values[dst_gslot]->ndim != out_f->ndim) goto done;
                for (int d = 0; d < out_f->ndim; d++) {
                    if (values[dst_gslot]->dimensions[d] != out_f->dimensions[d]) goto done;
                    out_f->strides[d] = values[dst_gslot]->strides[d];
                }
                out_f->c_contiguous = values[dst_gslot]->c_contiguous;
                data[out_slot] = data[dst_gslot];
                if (is_final) {
                    used_inplace_return = 1;
                    inplace_return_obj = inputs[dst_gslot];
                }
            }
            else if (!is_final) {
                /* Reuse a dead heap-owned temporary input buffer in-place if shapes match! */
                int reused = 0;
                uint64_t rel_mask = hybrid->stage_release_mask[s];
                for (uint8_t k = 0; k < ew->input_count; k++) {
                    uint8_t gslot = ew->input_slots[k];
                    if (heap_owned[gslot] && (rel_mask & (UINT64_C(1) << gslot)) &&
                        values[gslot]->ndim == out_f->ndim && values[gslot]->c_contiguous &&
                        memcmp(values[gslot]->dimensions, out_f->dimensions,
                               (size_t)out_f->ndim * sizeof(npy_intp)) == 0) {
                        data[out_slot] = data[gslot];
                        heap_owned[out_slot] = 1;
                        heap_owned[gslot] = 0;
                        reused = 1;
                        break;
                    }
                }
                if (!reused) {
                    size_t nbytes = (size_t)(total > 0 ? total : 1) * (size_t)itemsize;
                    data[out_slot] = PyMem_Malloc(nbytes);
                    if (!data[out_slot]) { PyErr_NoMemory(); goto error; }
                    heap_owned[out_slot] = 1;
                    crossjit_stats.internal_allocations++;
                    crossjit_stats.internal_buffer_bytes += nbytes;
                }
            }
            else if (!final_is_scalar) {
                final_output = (PyArrayObject *)PyArray_SimpleNew(
                    out_f->ndim, out_f->dimensions, typenum);
                if (!final_output) goto error;
                data[out_slot] = PyArray_BYTES(final_output);
                crossjit_stats.output_allocations++;
            }
            else {
                data[out_slot] = PyMem_Malloc((size_t)itemsize);
                if (!data[out_slot]) { PyErr_NoMemory(); goto error; }
                heap_owned[out_slot] = 1;
            }
            (void)using_ext_dst;
            values[out_slot] = out_f;

            const void *ew_in_ptrs[CJ_MAX_INPUTS];
            intptr_t ew_in_strides[CJ_MAX_INPUTS][NPY_MAXDIMS];
            uint32_t ew_scalar_mask = 0;
            memset(ew_in_strides, 0, (size_t)ew->input_count * sizeof(ew_in_strides[0]));
            for (uint8_t k = 0; k < ew->input_count; k++) {
                uint8_t gslot = ew->input_slots[k];
                ew_in_ptrs[k] = data[gslot];
                const NumpyCrossJitArrayFact *in_f = values[gslot];
                if (in_f->ndim == 0) {
                    ew_scalar_mask |= (1u << k);
                }
                else {
                    int lead = out_f->ndim - in_f->ndim;
                    for (int ax = 0; ax < in_f->ndim; ax++) {
                        ew_in_strides[k][lead + ax] =
                            in_f->dimensions[ax] == 1 ? 0 : (intptr_t)in_f->strides[ax];
                    }
                }
            }
            intptr_t out_st_arr[NPY_MAXDIMS] = {0};
            for (int ax = 0; ax < out_f->ndim; ax++) out_st_arr[ax] = (intptr_t)out_f->strides[ax];

            CjKernelExecCtx ctx = {
                .nodes = ew->nodes,
                .node_count = ew->node_count,
                .input_count = ew->input_count,
                .scalar_mask = ew_scalar_mask,
                .output_slot = ew->output_slot,
                .dtype_kind = (uint8_t)dk,
                .elem_bytes = (intptr_t)itemsize,
                .inputs = ew_in_ptrs,
                .input_strides = &ew_in_strides[0][0],
                .stride_row_len = NPY_MAXDIMS,
                .ndim = out_f->ndim,
                .dimensions = (const intptr_t *)out_f->dimensions,
                .out = data[out_slot],
                .out_strides = out_st_arr,
                .size = (intptr_t)total,
                .user_data = (void *)(intptr_t)typenum,
                .allow_out_alias = 1,
            };
            ctx.fp_policy = g_numpy_crossjit_fp_policy;
            if (!cj_dispatch_execute(
                    &ew->dispatch, &ctx, cj_kernel_exec_tiera_simd,
                    numpy_crossjit_tierb_ensure_loaded,
                    g_tierb_loader.compile_1d, g_tierb_loader.compile_2d,
                    &crossjit_stats.v4_tierb_exec_hit)) {
                goto done;
            }
        }
        else if (st->kind == CJ_STAGE_CONTRACTION) {
            const CjContractionStage *c = &st->u.contraction;
            const NumpyCrossJitArrayFact *lf = values[c->lhs_slot];
            const NumpyCrossJitArrayFact *rf = values[c->rhs_slot];
            NumpyCrossJitStage tmp_stage;
            memset(&tmp_stage, 0, sizeof(tmp_stage));
            uint8_t shape_op = (c->provider_op == NUMPY_CROSSJIT_OUTER) ?
                NUMPY_CROSSJIT_OUTER : NUMPY_CROSSJIT_MATMUL;
            if (!numpy_crossjit_stage_shape(shape_op, lf, rf, &tmp_stage)) {
                goto done;
            }
            *out_f = tmp_stage.domain;
            if (is_final && tmp_stage.scalar_result) final_is_scalar = 1;
            npy_intp total = (npy_intp)numpy_crossjit_domain_elements(out_f);

            double alpha = (c->alpha_slot != CJ_SLOT_NONE) ? scalar_f64_vals[c->alpha_slot] : 1.0;
            if (c->neg_product) alpha = -alpha;
            double beta = (c->beta_slot != CJ_SLOT_NONE) ? scalar_f64_vals[c->beta_slot] :
                          (c->has_beta_one ? 1.0 : 0.0);
            const NumpyCrossJitArrayFact *acc_f =
                (c->accum_slot != CJ_SLOT_NONE) ? values[c->accum_slot] : NULL;
            const char *acc_p =
                (c->accum_slot != CJ_SLOT_NONE) ? data[c->accum_slot] : NULL;

            if (c->is_inplace_accum) {
                PyObject *dst_pyobj = NULL;
                if (c->accum_slot < guards->input_count) {
                    dst_pyobj = inputs[c->accum_slot];
                    PyArrayObject *darr = (PyArrayObject *)dst_pyobj;
                    if (!PyArray_ISWRITEABLE(darr)) goto done;
                }
                else if (plan->inplace_root && plan->inplace_dst_slot < guards->input_count &&
                         data[c->accum_slot] == data[plan->inplace_dst_slot]) {
                    dst_pyobj = inputs[plan->inplace_dst_slot];
                }
                else {
                    goto done;
                }
                if (acc_f->ndim != out_f->ndim) goto done;
                for (int d = 0; d < out_f->ndim; d++) {
                    if (acc_f->dimensions[d] != out_f->dimensions[d]) goto done;
                    out_f->strides[d] = acc_f->strides[d];
                }
                out_f->c_contiguous = acc_f->c_contiguous;
                /* Ensure lhs/rhs do not alias destination in-place array. */
                if ((c->lhs_slot < guards->input_count &&
                     numpy_crossjit_store_alias_check(data[c->accum_slot], out_f->ndim,
                         out_f->dimensions, out_f->strides, itemsize,
                         (PyArrayObject *)inputs[c->lhs_slot]) != 1) ||
                    (c->rhs_slot < guards->input_count &&
                     numpy_crossjit_store_alias_check(data[c->accum_slot], out_f->ndim,
                         out_f->dimensions, out_f->strides, itemsize,
                         (PyArrayObject *)inputs[c->rhs_slot]) != 1)) {
                    goto done;
                }
                data[out_slot] = data[c->accum_slot];
                if (is_final) {
                    used_inplace_return = 1;
                    inplace_return_obj = dst_pyobj;
                }
            }
            else if (is_final && ext_dst_ptr != NULL) {
                if (ext_dst_ndim != out_f->ndim) goto done;
                for (int d = 0; d < ext_dst_ndim; d++) {
                    if (ext_dst_dims[d] != out_f->dimensions[d]) goto done;
                }
                /* Ensure lhs/rhs do not alias ext_dst_ptr (accum == ext_dst_ptr IS allowed!). */
                if ((c->lhs_slot < guards->input_count &&
                     numpy_crossjit_store_alias_check(ext_dst_ptr, ext_dst_ndim,
                         ext_dst_dims, ext_dst_strides, itemsize,
                         (PyArrayObject *)inputs[c->lhs_slot]) != 1) ||
                    (c->rhs_slot < guards->input_count &&
                     numpy_crossjit_store_alias_check(ext_dst_ptr, ext_dst_ndim,
                         ext_dst_dims, ext_dst_strides, itemsize,
                         (PyArrayObject *)inputs[c->rhs_slot]) != 1)) {
                    goto done;
                }
                /* If accum is a different array that partially overlaps ext_dst, abort direct store. */
                if (c->accum_slot != CJ_SLOT_NONE && c->accum_slot < guards->input_count &&
                    acc_p != ext_dst_ptr) {
                    int rel = numpy_crossjit_store_alias_check(ext_dst_ptr, ext_dst_ndim,
                        ext_dst_dims, ext_dst_strides, itemsize,
                        (PyArrayObject *)inputs[c->accum_slot]);
                    if (rel == 0) goto done;
                }
                data[out_slot] = ext_dst_ptr;
                for (int d = 0; d < ext_dst_ndim; d++) out_f->strides[d] = ext_dst_strides[d];
                out_f->c_contiguous = PyArray_IS_C_CONTIGUOUS(ext_dst_arr) &&
                    (ext_dst_ndim == PyArray_NDIM(ext_dst_arr)) ? 1 : 0;
            }
            else if (!is_final) {
                size_t nbytes = (size_t)(total > 0 ? total : 1) * (size_t)itemsize;
                data[out_slot] = PyMem_Malloc(nbytes);
                if (!data[out_slot]) { PyErr_NoMemory(); goto error; }
                heap_owned[out_slot] = 1;
                crossjit_stats.internal_allocations++;
                crossjit_stats.internal_buffer_bytes += nbytes;
            }
            else if (!final_is_scalar) {
                final_output = (PyArrayObject *)PyArray_SimpleNew(
                    out_f->ndim, out_f->dimensions, typenum);
                if (!final_output) goto error;
                data[out_slot] = PyArray_BYTES(final_output);
                crossjit_stats.output_allocations++;
            }
            else {
                data[out_slot] = PyMem_Malloc((size_t)itemsize);
                if (!data[out_slot]) { PyErr_NoMemory(); goto error; }
                heap_owned[out_slot] = 1;
            }
            values[out_slot] = out_f;

            int blas_done = 0;
#if defined(HAVE_CBLAS)
            if (c->provider_op == NUMPY_CROSSJIT_OUTER) {
                blas_done = numpy_cj_exec_outer_cblas(
                    lf, data[c->lhs_slot], rf, data[c->rhs_slot],
                    out_f, data[out_slot], acc_f, acc_p, alpha, beta);
            }
            else {
                blas_done = numpy_cj_exec_contraction_cblas(
                    lf, data[c->lhs_slot], rf, data[c->rhs_slot],
                    out_f, data[out_slot], acc_f, acc_p, alpha, beta);
            }
#if NPY_BLAS_CHECK_FPE_SUPPORT
            if (blas_done && !npy_blas_supports_fpe()) {
                npy_clear_floatstatus_barrier(&fp_barrier);
            }
#endif
#endif
            if (!blas_done) {
                if (acc_f != NULL || alpha != 1.0 || beta != 0.0 ||
                    (is_final && ext_dst_ptr != NULL && !out_f->c_contiguous)) {
                    goto done;
                }
                numpy_crossjit_stage_matmul(lf, rf, out_f,
                    data[c->lhs_slot], data[c->rhs_slot], data[out_slot]);
                if (PyErr_Occurred()) goto error;
            }
        }
        else if (st->kind == CJ_STAGE_REDUCTION) {
            const NumpyCrossJitStage *meta = &plan->stages[st->u.native.orig_index];
            const NumpyCrossJitArrayFact *in_f = values[st->u.native.left];
            npy_bool reduced[NPY_MAXDIMS] = {0};
            for (uint8_t a = 0; a < meta->axis_count; a++) {
                if (meta->axes[a] >= in_f->ndim || in_f->dimensions[meta->axes[a]] == 0) goto done;
                reduced[meta->axes[a]] = 1;
            }
            for (uint8_t d = 0; d < in_f->ndim; d++) {
                if (!reduced[d] || meta->keepdims) {
                    out_f->dimensions[out_f->ndim++] = reduced[d] ? 1 : in_f->dimensions[d];
                }
            }
            if (!numpy_crossjit_stage_contiguous(out_f)) goto done;
            if (is_final && out_f->ndim == 0) final_is_scalar = 1;
            npy_intp total = (npy_intp)numpy_crossjit_domain_elements(out_f);

            if (!is_final) {
                size_t nbytes = (size_t)(total > 0 ? total : 1) * (size_t)itemsize;
                data[out_slot] = PyMem_Malloc(nbytes);
                if (!data[out_slot]) { PyErr_NoMemory(); goto error; }
                heap_owned[out_slot] = 1;
                crossjit_stats.internal_allocations++;
                crossjit_stats.internal_buffer_bytes += nbytes;
            }
            else if (ext_dst_ptr != NULL) {
                goto done; /* let store fallback handle reduction -> store copy */
            }
            else if (!final_is_scalar) {
                final_output = (PyArrayObject *)PyArray_SimpleNew(
                    out_f->ndim, out_f->dimensions, typenum);
                if (!final_output) goto error;
                data[out_slot] = PyArray_BYTES(final_output);
                crossjit_stats.output_allocations++;
            }
            else {
                data[out_slot] = PyMem_Malloc((size_t)itemsize);
                if (!data[out_slot]) { PyErr_NoMemory(); goto error; }
                heap_owned[out_slot] = 1;
            }
            values[out_slot] = out_f;
            int is_sum = (meta->semantic_op == NUMPY_CROSSJIT_ADD_REDUCE ||
                          meta->semantic_op == NUMPY_CROSSJIT_SUM);
            if (!numpy_crossjit_fast_reduce(
                    in_f, data[st->u.native.left], out_f, data[out_slot],
                    meta->axis_count, meta->axes, meta->keepdims, is_sum)) {
                PyArrayObject *iv = (PyArrayObject *)PyArray_New(
                    &PyArray_Type, in_f->ndim, in_f->dimensions, in_f->typenum,
                    in_f->strides, data[st->u.native.left], 0, NPY_ARRAY_ALIGNED, NULL);
                if (!iv) goto error;
                PyArrayObject *ov = (PyArrayObject *)PyArray_New(
                    &PyArray_Type, out_f->ndim, out_f->dimensions, out_f->typenum,
                    out_f->strides, data[out_slot], 0,
                    NPY_ARRAY_ALIGNED | NPY_ARRAY_WRITEABLE, NULL);
                if (!ov) { Py_DECREF(iv); goto error; }
                PyUFuncObject *ufunc = (PyUFuncObject *)(is_sum ? crossjit_state.add : crossjit_state.maximum);
                PyArrayObject *red = numpy_crossjit_reduce_no_callbacks(
                    ufunc, iv, ov, meta->axis_count, (int *)meta->axes, meta->keepdims);
                Py_DECREF(iv);
                Py_DECREF(ov);
                if (!red) goto error;
                Py_DECREF(red);
            }
        }
        else {
            /* CJ_STAGE_NATIVE_OP (e.g. add.outer) */
            const NumpyCrossJitArrayFact *lf = values[st->u.native.left];
            const NumpyCrossJitArrayFact *rf = values[st->u.native.right];
            NumpyCrossJitStage tmp_stage;
            memset(&tmp_stage, 0, sizeof(tmp_stage));
            if (!numpy_crossjit_stage_shape(NUMPY_CROSSJIT_ADD_OUTER, lf, rf, &tmp_stage)) goto done;
            *out_f = tmp_stage.domain;
            npy_intp total = (npy_intp)numpy_crossjit_domain_elements(out_f);
            if (!is_final) {
                size_t nbytes = (size_t)(total > 0 ? total : 1) * (size_t)itemsize;
                data[out_slot] = PyMem_Malloc(nbytes);
                if (!data[out_slot]) { PyErr_NoMemory(); goto error; }
                heap_owned[out_slot] = 1;
            }
            else if (ext_dst_ptr != NULL) {
                goto done;
            }
            else {
                final_output = (PyArrayObject *)PyArray_SimpleNew(
                    out_f->ndim, out_f->dimensions, typenum);
                if (!final_output) goto error;
                data[out_slot] = PyArray_BYTES(final_output);
                crossjit_stats.output_allocations++;
            }
            values[out_slot] = out_f;
            CjKernelNode node = { CJ_OP_ADD, 0, 1, 2 };
            const void *args[2] = { data[st->u.native.left], data[st->u.native.right] };
            intptr_t strides[2][NPY_MAXDIMS];
            memset(strides, 0, sizeof(strides));
            for (int ax = 0; ax < lf->ndim; ax++) strides[0][ax] = (intptr_t)lf->strides[ax];
            for (int ax = 0; ax < rf->ndim; ax++) strides[1][lf->ndim + ax] = (intptr_t)rf->strides[ax];
            intptr_t ost[NPY_MAXDIMS] = {0};
            for (int ax = 0; ax < out_f->ndim; ax++) ost[ax] = (intptr_t)out_f->strides[ax];
            CjKernelExecCtx sctx = {
                .nodes = &node, .node_count = 1, .input_count = 2,
                .output_slot = 2, .dtype_kind = (uint8_t)dk,
                .elem_bytes = (intptr_t)itemsize,
                .inputs = args, .input_strides = &strides[0][0],
                .stride_row_len = NPY_MAXDIMS, .ndim = out_f->ndim,
                .dimensions = (const intptr_t *)out_f->dimensions,
                .out = data[out_slot], .out_strides = ost,
                .size = (intptr_t)total,
            };
            if (!cj_kernel_exec_tiera_simd(&sctx)) goto done;
        }

        if (npy_get_floatstatus_barrier(&fp_barrier)) {
            if (!plan->inplace_root) goto done;
        }

        /* Release dead intermediate buffers. */
        uint64_t rmask = hybrid->stage_release_mask[s];
        while (rmask) {
            uint8_t rslot = (uint8_t)__builtin_ctzll(rmask);
            rmask &= rmask - 1;
            if (heap_owned[rslot]) {
                PyMem_Free(data[rslot]);
                heap_owned[rslot] = 0;
                data[rslot] = NULL;
            }
        }
    }

    if (ext_dst_ptr != NULL) {
        crossjit_stats.stage_exec_hit++;
        status = PYJIT_RESULT_HIT;
        goto done;
    }
    if (used_inplace_return) {
        *result = Py_NewRef(inplace_return_obj);
        crossjit_stats.stage_exec_hit++;
        status = PYJIT_RESULT_HIT;
        goto done;
    }
    if (final_is_scalar) {
        PyArray_Descr *descr = PyArray_DescrFromType(typenum);
        if (!descr) goto error;
        *result = PyArray_Scalar(data[hybrid->output_slot], descr, NULL);
        Py_DECREF(descr);
        if (!*result) goto error;
        crossjit_stats.output_allocations++;
    }
    else {
        *result = (PyObject *)final_output;
        final_output = NULL;
    }
    crossjit_stats.stage_exec_hit++;
    status = PYJIT_RESULT_HIT;
    goto done;
error:
    status = PYJIT_RESULT_ERROR;
done:
    for (uint8_t i = 0; i < CJ_MAX_SLOTS; i++) {
        if (heap_owned[i]) PyMem_Free(data[i]);
    }
    Py_XDECREF(final_output);
    return numpy_crossjit_record_exec(status, started, 0, 0);
}

static PyJitResult
numpy_crossjit_execute_hybrid_store(
    struct PyJitExecPlan *plan,
    PyObject *const *inputs,
    PyArrayObject *dst_arr,
    char *dst_ptr,
    int dst_ndim,
    const npy_intp *dst_dims,
    const npy_intp *dst_strides,
    uint64_t started)
{
    return numpy_crossjit_execute_hybrid_ex(
        plan, inputs, NULL, dst_arr, dst_ptr, dst_ndim, dst_dims, dst_strides, started);
}

static PyJitResult
numpy_crossjit_execute_stages(struct PyJitExecPlan *plan, PyObject *const *inputs,
                              PyObject **result, uint64_t started)
{
    if (plan->hybrid != NULL) {
        return numpy_crossjit_execute_hybrid_ex(
            plan, inputs, result, NULL, NULL, 0, NULL, NULL, started);
    }
    const struct PyJitGuardPlan *guards = plan->guards;
    NumpyCrossJitStageContext context;
    context.plan = plan;
    context.output = NULL;
    memset(context.heap_owned, 0, (size_t)(guards->input_count + plan->stage_count));
    char **data = context.data;
    uint8_t *heap_owned = context.heap_owned;
    double scalars[CJ_MAX_INPUTS];
    float float_scalars[CJ_MAX_INPUTS];
    npy_int64 int_scalars[CJ_MAX_INPUTS];
    npy_int32 int32_scalars[CJ_MAX_INPUTS];
    const NumpyCrossJitArrayFact **values = context.values;
    PyJitResult status = PYJIT_RESULT_MISS;
    npy_clear_floatstatus_barrier(&context.barrier);
    for (uint8_t i = 0; i < guards->input_count; i++) {
        values[i] = &guards->inputs[i];
        if (guards->constant_mask & (1u << i)) continue;
        if (guards->scalar_mask & (1u << i)) {
            if (guards->domain.typenum != NPY_FLOAT && guards->domain.typenum != NPY_DOUBLE) {
                npy_int64 v = (guards->numpy_int_scalar_mask & (1u << i)) ?
                    numpy_crossjit_int64_value(inputs[i]) : PyLong_AsLongLong(inputs[i]);
                if (PyErr_Occurred()) goto error;
                if (values[i]->typenum == NPY_INT) { int32_scalars[i] = (npy_int32)v; data[i] = (char *)&int32_scalars[i]; }
                else { int_scalars[i] = v; data[i] = (char *)&int_scalars[i]; }
                continue;
            }
            double v = (guards->numpy_int_scalar_mask & (1u << i)) ?
                (double)numpy_crossjit_int64_value(inputs[i]) :
                (guards->int_scalar_mask & (1u << i)) ?
                PyLong_AsDouble(inputs[i]) :
                ((guards->float_scalar_mask & (1u << i)) ?
                 (double)PyArrayScalar_VAL(inputs[i], Float) :
                 PyFloat_AS_DOUBLE(inputs[i]));
            if (values[i]->typenum == NPY_FLOAT) { float_scalars[i] = (float)v; data[i] = (char *)&float_scalars[i]; }
            else { scalars[i] = v; data[i] = (char *)&scalars[i]; }
        }
        else {
            PyArrayObject *arr = (PyArrayObject *)inputs[i];
            data[i] = PyArray_BYTES(arr);
            if (guards->shape_polymorphic) {
                NumpyCrossJitArrayFact *rf = &context.rt_facts[i];
                rf->typenum = PyArray_TYPE(arr);
                rf->ndim = (uint8_t)PyArray_NDIM(arr);
                rf->c_contiguous = PyArray_IS_C_CONTIGUOUS(arr);
                rf->native_byteorder = 1;
                rf->aligned = 1;
                memcpy(rf->dimensions, PyArray_DIMS(arr), (size_t)rf->ndim * sizeof(npy_intp));
                memcpy(rf->strides, PyArray_STRIDES(arr), (size_t)rf->ndim * sizeof(npy_intp));
                values[i] = rf;
            }
        }
    }
    for (uint8_t i = 0; i < plan->stage_count; i++) {
        PyJitResult st = numpy_crossjit_invoke_stage(&context, i);
        numpy_crossjit_release_stage_values(&context, plan->stage_release_mask[i]);
        if (st == PYJIT_RESULT_ERROR) goto error;
        if (st != PYJIT_RESULT_HIT) goto done;
    }
    if (plan->stages[plan->stage_count - 1].scalar_result) {
        PyArray_Descr *descr = PyArray_DescrFromType(guards->domain.typenum);
        if (!descr) goto error;
        *result = PyArray_Scalar(data[plan->output_slot], descr, NULL);
        Py_DECREF(descr);
        if (!*result) goto error;
        crossjit_stats.output_allocations++;
    }
    else {
        *result = (PyObject *)context.output;
        context.output = NULL;
    }
    crossjit_stats.stage_exec_hit++;
    status = PYJIT_RESULT_HIT;
    goto done;
error:
    status = PYJIT_RESULT_ERROR;
done:
    for (uint8_t i = 0; i < plan->stage_count; i++) {
        NumpyCrossJitStage *stage = &plan->stages[i];
        if (heap_owned[stage->output]) PyMem_Free(data[stage->output]);
    }
    Py_XDECREF(context.output);
    return numpy_crossjit_record_exec(status, started, 0, 0);
}
