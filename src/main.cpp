#include "solver.h"
#include <iostream>
int main()
{
    cfr_solver kuhn_solver = cfr_solver();
    kuhn_solver.train_kuhn_external(100000);
    std::cout << "CFR calls: " << kuhn_solver.cfr_calls << "\n";
    std::cout << "Terminal nodes: " << kuhn_solver.terminal_count << "\n";
    std::cout << "Chance nodes: " << kuhn_solver.chance_count << "\n";
    std::cout << "Decision nodes: " << kuhn_solver.decision_count << "\n";
}