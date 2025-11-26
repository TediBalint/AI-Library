using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Utils
{
	public static class Functional
	{
		public static Value Tanh(Value val) => val.Tanh();
		public static Value ReLU(Value val) => val.ReLU();
		public static Value Sigmoid(Value val) => val.Sigmoid();
		public static Value Identity(Value val) => val;
		public static List<Value> SoftMax(List<Value> values)
		{
			Value sum = 0;
			foreach (Value v in values) sum += v.Exp();
			List<Value> output = new List<Value>();
			foreach (Value item in values) output.Add(item.Exp() / sum);
			return output;
		}
		public static Value CrossEntropyLoss(List<Value> probs, List<Value> target)
		{
			Value loss = 0;
			for (int i = 0; i < probs.Count; i++)
			{
				loss += target[i] * (-probs[i].Log());
			}
			return loss;
		}
		public static Value MSE(List<Value> preds, List<Value> target)
		{
			Value output = 0;
			for (int i = 0; i < preds.Count; i++)
				output += preds[i] - target[i] ^ 2;
			return output / preds.Count;
		}

		public static Value RMSE(List<Value> preds, List<Value> target)
		{
			Value output = 0;
			for (int i = 0; i < preds.Count; i++)
				output += preds[i] - target[i] ^ 2;
			return output; 
		}
		public static Value BCE(Value yPred, Value yTrue)
		{
			double eps = 1e-12;
			return -(yTrue * yPred.Log() + (1 - yTrue) * (1 - yPred).Log());
		}
	}
}
