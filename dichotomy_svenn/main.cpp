#include <iostream>
#include <chrono>
#include <functional>
#include <iomanip>
#include <stdexcept>
#include <cmath>

using namespace std;

using ObjectiveFunction = function<double(double)>;

double firstFun(double x)
{
    return (x - 2) * (x - 2) + 1;
}

double secondFun(double x)
{
    return (x + 3) * (x + 3) + 1;
}

double thirdFun(double x)
{
    return x * x + 4 * x + 7;
}

struct SvenResult {
    double leftBound;
    double rightBound;

    double elapsedTimeMs;

    void print(std::ostream& os = std::cout, int precision = 6) const {
        const std::string line = "+------------------+--------------------+";
        
        os << line << "\n"
           << "|        Swann's Method Results         |\n"
           << line << "\n"
           << "| Left Bound       | " << std::setw(18) << std::fixed << std::setprecision(precision) << leftBound << " |\n"
           << "| Right Bound      | " << std::setw(18) << std::fixed << std::setprecision(precision) << rightBound << " |\n"
           << "| Interval Length  | " << std::setw(18) << std::fixed << std::setprecision(precision) << (rightBound - leftBound) << " |\n"
           << line << "\n"
           << "| Elapsed Time(ms) | " << std::setw(18) << std::fixed << std::setprecision(3) << elapsedTimeMs << " |\n"
           << line << "\n";
    }
};

struct OptimizationResult
{
    double xMin;
    double fMin;

    double leftBound;
    double rightBound;

    int iterations;
    int functionEvaluations;
 
    double elapsedTimeMs;
};

SvenResult sven(const ObjectiveFunction& targetFunction, double x0, double step) {
    auto start = chrono::steady_clock::now();

    double x0Value = targetFunction(x0);

    double leftPoint = x0 - step;
    double rightPoint = x0 + step;

    double leftValue = targetFunction(leftPoint);
    double rightValue = targetFunction(rightPoint);

    if (leftValue <= x0Value && rightValue <= x0Value) {
        throw std::invalid_argument("Func is not unimodal with minimum!");
    } 

    if (leftValue >= x0Value && rightValue >= x0Value) {
        auto end = chrono::steady_clock::now();
        double time = chrono::duration<double, milli>(end - start).count();
        return SvenResult{
            leftPoint,
            rightPoint,
            time
        };
    }

    bool goLeft = true;

    if (rightValue < x0Value ) { 
        goLeft = false;
    }

    double nextX = 0;
    double nextValue;
    double previousX = x0;
    double previousValue = x0Value;

    int k = 1;

    while (true) {
        if (goLeft) {
            nextX = previousX - pow(2, k++) * step;
            nextValue = targetFunction(nextX);

            if (previousValue < nextValue) {
                break;
            }

            
        } else {
            nextX = previousX + pow(2, k++) * step;
            nextValue = targetFunction(nextX);
            
            if (previousValue < nextValue) {
                break;
            }
        }
        previousX = nextX;
        previousValue = nextValue;
    }

    auto end = chrono::steady_clock::now();
    double time = chrono::duration<double, milli>(end - start).count();

    if (goLeft) {
        return SvenResult{
            nextX,
            previousX,
            time
        };
    }

    return SvenResult{
        previousX,
        nextX,
        time
    };
}

OptimizationResult dichotomy(
    const ObjectiveFunction& targetFunction,
    double a,
    double b,
    double epsilon
) {
    if (!(a < b)) {
        throw invalid_argument("Invalid interval!");
    }

    if (!(epsilon > 0)) {
        throw invalid_argument("Epsilon must be positive!");
    }

    int functionEvaluations = 0;
    int iterations = 0;

    double delta = 0.2 * epsilon;

    auto start = chrono::steady_clock::now();

    while (b - a > epsilon) {
        double xMid = (b + a) / 2;
        double x1 = xMid - delta;
        double x2 = xMid + delta;
        
        double f1 = targetFunction(x1);
        ++functionEvaluations;

        double f2 = targetFunction(x2);
        ++functionEvaluations;


        if (f1 > f2) {
            a = x1;
        } else if (f2 > f1) {
            b = x2;
        } else {
            a = x1;
            b = x2;
        }

        ++iterations;
    }

    double xMidFinal = (a + b) / 2;
    double fFinal = targetFunction(xMidFinal);
    ++functionEvaluations;
        
    auto end = chrono::steady_clock::now();
    double elapsedTimeMs = chrono::duration<double, milli>(end - start).count(); 

    return OptimizationResult{
        xMidFinal,
        fFinal,
        a,
        b,
        iterations,
        functionEvaluations,
        elapsedTimeMs
    };
}

// Код только для вывода структуры
void printOptimizationResult(const OptimizationResult& result, int indexOfResult) {
    // Настройка вывода чисел с плавающей запятой (фиксированное количество знаков после запятой)
    std::cout << std::fixed;

    std::cout << "===== FUNCTION " << indexOfResult << " =====\n";
    
    // Вывод Minimum X с 5 знаками после запятой
    std::cout << std::left << std::setw(20) << "Minimum X:" 
              << std::setprecision(5) << result.xMin << "\n";
              
    // Вывод Minimum F(X) с 5 знаками после запятой
    std::cout << std::left << std::setw(20) << "Minimum F(X):" 
              << std::setprecision(5) << result.fMin << "\n";
              
    // Вывод интервала с 4 знаками после запятой
    std::cout << std::left << std::setw(20) << "Final interval:" << "[";
    std::cout << std::setprecision(4) << result.leftBound << ", " << result.rightBound << "]\n";
    
    // Вывод итераций и вызовов функций
    std::cout << std::left << std::setw(20) << "Iterations:" 
              << result.iterations << "\n";
    std::cout << std::left << std::setw(20) << "Function calls:" 
              << result.functionEvaluations << "\n";
              
    // Вывод времени выполнения с 3 знаками после запятой
    std::cout << std::left << std::setw(20) << "Execution time:" 
              << std::setprecision(3) << result.elapsedTimeMs << " ms\n";
}


int main()
{
    auto firstSven = sven(firstFun, 2, 5);
    auto secondSven = sven(secondFun, 0, 7);
    auto thirdSven = sven(thirdFun, -4, 3);

    firstSven.print();
    secondSven.print();
    thirdSven.print();


    auto firstResult = dichotomy(firstFun, firstSven.leftBound, firstSven.rightBound, 0.001);
    auto secondResult = dichotomy(secondFun, secondSven.leftBound, secondSven.rightBound, 0.0001);
    auto thirdResult = dichotomy(thirdFun, thirdSven.leftBound, thirdSven.rightBound, 0.0001);

    printOptimizationResult(firstResult, 1);
    printOptimizationResult(secondResult, 2);
    printOptimizationResult(thirdResult, 3);


    return 0;
}

