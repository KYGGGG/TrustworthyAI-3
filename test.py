from maraboupy import Marabou
import numpy as np

onnx_path = "mnist_tiny.onnx"


network = Marabou.read_onnx(onnx_path)


input_vars = network.inputVars[0]
for var in input_vars.flatten():
    network.setLowerBound(var, -1.0) 
    network.setUpperBound(var, 1.0)


output_vars = network.outputVars[0].flatten()


network.addInequality([output_vars[0], output_vars[1]], [-1.0, 1.0], -0.1)


exit_code, vals, stats = network.solve()

if exit_code == "sat":
    print("결과: SAT (제약 조건을 만족하는 입력이 존재함)")
elif exit_code == "unsat":
    print("결과: UNSAT (제약 조건을 만족하는 입력이 존재하지 않음)")
else:
    print(f"결과: {exit_code} (해결할 수 없음/타임아웃 등)")