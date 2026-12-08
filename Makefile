CXX = clang++
INCLUDES = -Iincludes
CXXFLAGS = -std=c++11 -gdwarf-4 -O0 -Wall -Wextra -Werror -pedantic -Wno-error=unused-parameter

CORE_SRC = src/node.cpp src/solver.cpp src/HandEvaluator.cpp src/info.cpp src/gameState.cpp \
	src/deep_cfr/state_encoder.cpp src/deep_cfr/strategy_utils.cpp \
	src/deep_cfr/game_rules.cpp src/deep_cfr/strategy.cpp \
	src/deep_cfr/training_data.cpp
SRC = src/main.cpp $(CORE_SRC)
OBJ = $(SRC:src/%.cpp=obj/%.o)
CORE_OBJ = $(CORE_SRC:src/%.cpp=obj/%.o)
# OMPEVAL_OBJ = OMPEval/omp/HandEvaluator.o

exec: bin/exec

deep: bin/deep_cfr_generate bin/leduc_exploitability

test: bin/deep_cfr_components_test bin/deep_cfr_generate bin/leduc_exploitability
	bin/deep_cfr_components_test
	PYTHONPATH=python python3 -m unittest tests/test_deep_cfr_pipeline.py

bin/exec: $(OBJ)
	mkdir -p bin
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(OBJ) -o $@

bin/deep_cfr_generate: obj/deep_cfr/main.o $(CORE_OBJ)
	mkdir -p bin
	$(CXX) $(CXXFLAGS) $(INCLUDES) obj/deep_cfr/main.o $(CORE_OBJ) -o $@

bin/leduc_exploitability: obj/deep_cfr/evaluate.o obj/deep_cfr/exploitability.o $(CORE_OBJ)
	mkdir -p bin
	$(CXX) $(CXXFLAGS) $(INCLUDES) $^ -o $@

bin/deep_cfr_components_test: tests/deep_cfr_components_test.cpp obj/deep_cfr/exploitability.o $(CORE_OBJ)
	mkdir -p bin
	$(CXX) $(CXXFLAGS) $(INCLUDES) $^ -o $@

obj/%.o: src/%.cpp
	mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

clean:
	rm -rf bin obj
