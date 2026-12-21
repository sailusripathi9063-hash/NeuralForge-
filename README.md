# NeuralForge-

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define INPUTS 2
#define HIDDEN 3
#define LEARNING_RATE 0.5
#define EPOCHS 10000

double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

double sigmoid_derivative(double x) {
    return x * (1.0 - x);
}

int main() {

    double input[4][INPUTS] = {
        {0, 0},
        {0, 1},
        {1, 0},
        {1, 1}
    };

    double target[4] = {0, 1, 1, 0};

    double w1[INPUTS][HIDDEN];
    double w2[HIDDEN];

    double hidden[HIDDEN];
    double output;

    double hidden_bias[HIDDEN] = {0};
    double output_bias = 0;

    for (int i = 0; i < INPUTS; i++)
        for (int j = 0; j < HIDDEN; j++)
            w1[i][j] = ((double)rand() / RAND_MAX) - 0.5;

    for (int i = 0; i < HIDDEN; i++)
        w2[i] = ((double)rand() / RAND_MAX) - 0.5;

    for (int epoch = 0; epoch < EPOCHS; epoch++) {

        for (int sample = 0; sample < 4; sample++) {

            // Forward propagation
            for (int j = 0; j < HIDDEN; j++) {
                double sum = hidden_bias[j];

                for (int i = 0; i < INPUTS; i++)
                    sum += input[sample][i] * w1[i][j];

                hidden[j] = sigmoid(sum);
            }

            double sum = output_bias;

            for (int j = 0; j < HIDDEN; j++)
                sum += hidden[j] * w2[j];

            output = sigmoid(sum);

            // Backpropagation
            double error = target[sample] - output;
            double output_delta =
                error * sigmoid_derivative(output);

            double hidden_delta[HIDDEN];

            for (int j = 0; j < HIDDEN; j++) {
                hidden_delta[j] =
                    output_delta * w2[j] *
                    sigmoid_derivative(hidden[j]);
            }

            // Update output weights
            for (int j = 0; j < HIDDEN; j++)
                w2[j] += LEARNING_RATE *
                         output_delta * hidden[j];

            output_bias += LEARNING_RATE * output_delta;

            // Update hidden weights
            for (int i = 0; i < INPUTS; i++) {
                for (int j = 0; j < HIDDEN; j++) {
                    w1[i][j] += LEARNING_RATE *
                                hidden_delta[j] *
                                input[sample][i];
                }
            }

            for (int j = 0; j < HIDDEN; j++)
                hidden_bias[j] +=
                    LEARNING_RATE * hidden_delta[j];
        }
    }

    printf("\n===== NeuralForge AI =====\n");

    for (int sample = 0; sample < 4; sample++) {

        for (int j = 0; j < HIDDEN; j++) {
            double sum = hidden_bias[j];

            for (int i = 0; i < INPUTS; i++)
                sum += input[sample][i] * w1[i][j];

            hidden[j] = sigmoid(sum);
        }

        double sum = output_bias;

        for (int j = 0; j < HIDDEN; j++)
            sum += hidden[j] * w2[j];

        output = sigmoid(sum);

        printf("%g XOR %g = %.4f\n",
               input[sample][0],
               input[sample][1],
               output);
    }

    return 0;
}
