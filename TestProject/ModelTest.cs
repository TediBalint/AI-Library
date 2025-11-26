using AI_Library.Data.Dataset;
using AI_Library.Model;
using AI_Library.Model.Engine;
using AI_Library.Model.Layers;
using AI_Library.Optim;
using AI_Library.Optim.Scheduler;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace TestProject
{
    public class ModelTests
    {
        public class NormModel : Model
        {
            public NormModel() : base()
            {
                forward_layers.Add(new LinearLayer(2, 5));
                forward_layers.Add(new LayerNorm(5));
                forward_layers.Add(new ActivationLayer(Functional.ReLU));
                forward_layers.Add(new LinearLayer(5, 1));
                forward_layers.Add(new ActivationLayer(Functional.Sigmoid));
            }
        }
        public static void BaseModelTest()
        {
            Stopwatch sw = Stopwatch.StartNew();
            double LR = 0.1;
            int EPOCHS = 300;

            CircleClassifierDataset circleDataset = new CircleClassifierDataset(500, 0.5, 0.5, 1.0, 1.2);
            RandomGen.SetSeed(42);
            Model model = new NormModel();
            Adam optimizer = new Adam(model.Parameters(), _lr: LR);
            StepLRScheduler scheduler = new StepLRScheduler(optimizer, 500);
            for (int i = 0; i < EPOCHS; i++)
            {
                Value loss = 0;
                foreach ((List<Value> X, Value y) in circleDataset)
                {
                    loss += Functional.BCE(model.Forward(X)[0], y);
                }
                optimizer.zero_grad();
                loss.Backward();
                optimizer.step();
                if ((i + 1) % 10 == 0) Console.WriteLine($"Epoch: {i + 1}| Loss: {loss.data / circleDataset.Count}");
                scheduler.step();
            }
            sw.Stop();
            optimizer.PrintParameters();
            Console.WriteLine($"\nTraining Time: {sw.ElapsedMilliseconds} ms");
        }
    }
}
