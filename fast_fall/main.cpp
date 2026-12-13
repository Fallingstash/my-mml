#include <iostream>
#include <autodiff/forward/real.hpp>
#include <autodiff/forward/real/eigen.hpp>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <iomanip>
#include <functional>
#include <chrono>

using namespace autodiff;

using Point = std::vector<double>;

using GradientType = Eigen::VectorXd;

using ObjectiveFunction = std::function<double(double)>;


real f(const ArrayXreal& x) {
    return x[0] * x[0] + 4 * x[1] * x[1];
}

struct GradientResult {
    Point vectorGradient;
    double valueFunction;

    void printVector() {
        std::cout << "_\n\n";
        for (size_t i = 0; i < vectorGradient.size(); ++i) {
            std::cout << "( " << vectorGradient[i] << " )\n";
        }
        std::cout << "_\n";

    }

    void printResult() {
        std::cout << "value = " << valueFunction << "\n";

    }
};

GradientResult getGradient(const Point& xPoint) {
    ArrayXreal x(xPoint.size());
    for (size_t i = 0; i < xPoint.size(); ++i) {
        x[i] = xPoint[i];
    }

    GradientType grad;
    real valueFunction;
    gradient(f, wrt(x), at(x), valueFunction, grad);

    Point gradientVector;

    
    for (double variable : grad)  {
        gradientVector.push_back(variable);
    }

    return {
        gradientVector,
        valueFunction.val()
    };
}

double getFunctionValue(const Point& point) {
    ArrayXreal x(point.size());

    for (size_t i = 0; i < point.size(); ++i) {
        x[i] = point[i];

    }
    return f(x).val();
}

struct DataPoint {
    Point point;
    double value;

    void print() {
        std::cout << "Point\n";

        for (size_t i = 0; i < point.size(); ++i) {
            std::cout << point[i] << + " ";
        }
        std::cout << "\n";
    }
};

DataPoint getNewPoint(double step, const Point& stepVector, const Point& initialPoint) {
    Point newPoint;

    if (initialPoint.size() != stepVector.size()) {
        throw std::invalid_argument("Точка и градиент должны быть одной размерности!");
    }

    for (size_t i = 0; i < stepVector.size(); ++i) {
        newPoint.push_back(initialPoint[i] - stepVector[i] * step);
    }

    return {
        newPoint,
        getFunctionValue(newPoint)
    };

}

double getEuclideanNorm(const Point& vector) {
    double result = 0;

    for (size_t i = 0; i < vector.size(); ++i) {
        result += vector[i] * vector[i];
    }

    return std::sqrt(result);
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

SvenResult sven(const ObjectiveFunction& targetFunction, double x0, double step) {
    auto start = std::chrono::steady_clock::now();

    double x0Value = targetFunction(x0);

    double leftPoint = x0 - step;
    double rightPoint = x0 + step;

    double leftValue = targetFunction(leftPoint);
    double rightValue = targetFunction(rightPoint);

    if (leftValue <= x0Value && rightValue <= x0Value) {
        throw std::invalid_argument("Func is not unimodal with minimum!");
    } 

    if (leftValue >= x0Value && rightValue >= x0Value) {
        auto end = std::chrono::steady_clock::now();
        double time = std::chrono::duration<double, std::milli>(end - start).count();
        return SvenResult{
            leftPoint,
            rightPoint,
            time
        };
    }
    double previousX;
    double previousValue;

    bool goLeft = true;

    if (rightValue < x0Value ) { 
        goLeft = false;
        previousX = rightPoint;
        previousValue = rightValue;
    } else {
        previousX = leftPoint;
        previousValue = leftValue;
    }
    
    double nextX = 0;
    double nextValue;

    int k = 1;

    while (true) {
        if (goLeft) {
            nextX = previousX - pow(2, k++) * step;
            nextValue = targetFunction(nextX);

            if (previousValue <= nextValue) {
                break;
            }

            
        } else {
            nextX = previousX + pow(2, k++) * step;
            nextValue = targetFunction(nextX);
            
            if (previousValue <= nextValue) {
                break;
            }
        }
        previousX = nextX;
        previousValue = nextValue;
    }

    auto end = std::chrono::steady_clock::now();
    double time = std::chrono::duration<double, std::milli>(end - start).count();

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

OptimizationResult dichotomy(
    const ObjectiveFunction& targetFunction,
    double a,
    double b,
    double epsilon
) {
    if (!(a < b)) {
        throw std::invalid_argument("Invalid interval!");
    }

    if (!(epsilon > 0)) {
        throw std::invalid_argument("Epsilon must be positive!");
    }

    int functionEvaluations = 0;
    int iterations = 0;

    double delta = 0.2 * epsilon;

    auto start = std::chrono::steady_clock::now();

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
        
    auto end = std::chrono::steady_clock::now();
    double elapsedTimeMs = std::chrono::duration<double, std::milli>(end - start).count(); 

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

int main() {
    Point initialPoint;
    initialPoint.push_back(-100.0);
    initialPoint.push_back(300.0);
    
    
    auto test = getGradient(initialPoint);
    
    test.printResult();
    test.printVector();
    
    double seedStep = 0;
    double stepStep = 0.1;
    
    auto currentGradient = test.vectorGradient;
    auto previousPoint = initialPoint;
    
    double stepTolerance = 0.000001;
    
    double gradientTolerance = 0.01;
    double stop_condition = getEuclideanNorm(currentGradient);
    
    DataPoint newPoint = {initialPoint, test.valueFunction};
    
    GradientResult newDataPoint = test;
    
    size_t iterations = 0;
    
    
    while (stop_condition >= gradientTolerance  && iterations < 1000) {
        ++iterations;
        
        auto phi = [previousPoint, currentGradient](double t) {
            return getNewPoint(t, currentGradient, previousPoint).value;
        };

        SvenResult minInterval = sven(phi, seedStep, stepStep);

        OptimizationResult step = dichotomy(phi, minInterval.leftBound, minInterval.rightBound, stepTolerance);


        newPoint = getNewPoint(step.xMin, currentGradient, previousPoint);
        newDataPoint = getGradient(newPoint.point);
        
        previousPoint = newPoint.point;
        currentGradient = newDataPoint.vectorGradient;

        stop_condition = getEuclideanNorm(newDataPoint.vectorGradient);
        
    }

    bool converged = stop_condition < gradientTolerance ;
    bool maxIterationsReached = iterations >= 1000;

    if (converged && maxIterationsReached) {
        std::cout << "Stopped by condition and iteration limit\n";
    } else if (converged) {
        std::cout << "Stopped by condition\n";
        std::cout << "Iterations: " << iterations << "\n";
    } else {
        std::cout << "Stopped by iteration limit\n";
    }

    newDataPoint.printResult();
    
    newPoint.print();

    return 0;
}
