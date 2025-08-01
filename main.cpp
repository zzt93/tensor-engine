#include <iostream>

#include "include/config.h"
#include "include/parser.h"
#include "include/graph.h"
#include "include/engine.h"

using namespace tensorengine;
using namespace std;

shared_ptr<Tensor> getInputData(int);

int main(int argc, char **argv) {
    int test_case = 0;
    if (argc > 1) {
        test_case = atoi(argv[1]);
    }
    // 解析模型
    OnnxParser parser;
    Graph graph;
    parser.parse("model.onnx", graph, test_case);

    // 初始化引擎
    auto engine = make_shared<InferenceEngine>(graph); // 分配内存/加载权重

    // 执行推理
    auto context = engine->createExecutionContext();
    shared_ptr<Tensor> input = getInputData(test_case);
    if (g_testing) cout << "input: " << *input << endl;
    context->setInput("input_0", input);
    bool exec = context->execute();
    if (exec) {
        shared_ptr<Tensor> output = context->getOutput("output_0");
        cout << "output: " << *output << endl;
    }
}


shared_ptr<Tensor> getInputData(const int test_case) {
    switch (test_case) {
        case 0: {
            auto input = std::make_shared<Tensor>(g_dims.at("input"), DataType::FP32, g_device);
            input->fill(rands(input->size(), 0, 1));
            return input;
        }
        case 1: {
            auto input = std::make_shared<Tensor>(g_dims.at("input"), DataType::INT8, g_device);
            input->fill(randints<int8_t>(input->size(), int8_t(-4), int8_t(4)));
            return input;
        }
        default:
            assert(0);
    }
}
