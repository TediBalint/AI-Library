using AI_Library.Data.Dataset;
using AI_Library.Model;
using AI_Library.Model.Engine;
using AI_Library.Optim;
using AI_Library.Utils;
using System.Diagnostics;

namespace TestProject
{
	public class Program
	{
		static void Main(string[] args)
		{
			CircleClassifTest();
		}
		private static void CircleClassifTest()
		{
			Stopwatch sw = Stopwatch.StartNew();
			double LR = 0.001;
			int EPOCHS = 100;

			CircleClassifierDataset circleDataset = new CircleClassifierDataset(300, 0.5, 0.5, 1, 1.2);
			MLP model = new MLP(2, [30, 30, 1], [Functional.ReLU, Functional.ReLU, Functional.Sigmoid]);
			Adam optimizer = new Adam(model.Parameters(), _lr:LR);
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
			}
			sw.Stop();
			Console.WriteLine($"\nTraining Time: {sw.ElapsedMilliseconds} ms");
			//optimizer.PrintParameters();
		}
		private static void AdamTest()
		{
			Dataset dataset = new LineDataset(samples: 500);
			MLP model = new MLP(1, [5, 1]);
			Adam optimizer = new Adam(model.Parameters(), _lr:0.01, _weight_decay:0);
			Console.WriteLine(model.Parameters().Count);
			int EPOCHS = 1000;
			for (int i = 0; i < EPOCHS; i++)
			{
				List<Value> ypred = new List<Value>();
				List<Value> y_s = new List<Value>();
				foreach ((List<Value> X, Value y) in dataset)
				{
					ypred.Add(model.Forward(X)[0]);
					y_s.Add(y);
				}
				Value loss = Functional.RMSE(ypred, y_s);
				optimizer.zero_grad();
				loss.Backward();
				optimizer.step();
				if ((i + 1) % 100 == 0) Console.WriteLine($"Epoch: {i + 1}| Loss: {loss.data / dataset.Count}");
			}
			optimizer.PrintParameters();
		}
		private static void LineTest()
		{
			Dataset dataset = new LineDataset(samples:500);
			MLP model = new MLP(1, [1, 1]);
			SGD optimizer = new SGD(model.Parameters(), 0.00001, Regularization.L1, _lambda:0.0001);
			Console.WriteLine(model.Parameters().Count);
			int EPOCHS = 1000;
			for (int i = 0; i < EPOCHS; i++)
			{
				List<Value> ypred = new List<Value>();
				List<Value> y_s = new List<Value>();
				foreach ((List<Value> X, Value y) in dataset)
				{
					ypred.Add(model.Forward(X)[0]);
					y_s.Add(y);
				}
				Value loss = Functional.RMSE(ypred, y_s);
				optimizer.zero_grad();
				loss.Backward();
				optimizer.step();
				if ((i + 1) % 100 == 0) Console.WriteLine($"Epoch: {i + 1}| Loss: {loss.data / dataset.Count}");
			}
			optimizer.PrintParameters();
		}
		private static void MLPTtest()
		{
			// might be too difficult of a dataset
			List<List<Value>> xs = [
				[1, 2.3],
				[1.3, 5.1],
				[2.3, 1.4],
				[5.1, 2.3],
				[3.1, 4.9]
			];
			List<Value> ys = [6.5, 2.3, 1.8, 8.5, 2.5];

			Dataset dataset = new Dataset(xs, ys);
			MLP model = new MLP(2, [2,3,3, 1]);
			SGD optimizer = new SGD(model.Parameters());
			Console.WriteLine(model.Forward([1, 2.3])[0]);
			int EPOCHS = 1000;
			for (int i = 0; i < EPOCHS; i++) 
			{
				List<Value> ypred = new List<Value>();
				List<Value> y_s = new List<Value>();
				foreach ((List<Value> X, Value y) in dataset)
				{
					ypred.Add(model.Forward(X)[0]);
					y_s.Add(y);
				}
				Value loss = Functional.RMSE(ypred, y_s);
				optimizer.zero_grad();
				loss.Backward();
				optimizer.step();
				if ((i+1) % 100 == 0) Console.WriteLine($"Epoch: {i + 1}| Loss: {loss.data /dataset.Count}");
			}

			Console.WriteLine(model.Forward([1, 2.3])[0]);

		}
		private static void NeuronTest()
		{
			List<Value> inputs = [0, 2, 3, 5];
			Neuron neuron = new Neuron(4);
			int steps = 10;
			double lr = 0.1;
			for (int i = 0; i < steps; i++)
			{
				Value loss = neuron.Forward(inputs);
				foreach (Value val in neuron.Parameters()) val.grad = 0;
				loss.Backward();
				foreach (Value val in neuron.Parameters()) val.data -= val.grad * lr;
				Console.WriteLine(loss);
			}

		}
		private static void GradTest()
		{
			double lr = 0.01;
			Value a = new Value(2, _label: "a");
			Value b = new Value(-3, _label: "b");
			Value c = new Value(5, _label: "c");
			Value o = (a * b + c) ^ 2; o.label = "o";
			o.Backward();
			Console.WriteLine(o);
			a.data -= a.grad * lr;
			b.data -= b.grad * lr;
			c.data -= c.grad * lr;
			o = (a * b + c) ^ 2; o.label = "o";
			Console.WriteLine(o);
		}
	}
}
