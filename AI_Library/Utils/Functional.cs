using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Utils
{
	public static class Functional
	{
		public static Value Tanh(Value val) => val.Tanh();
		public static List<Value> Tanh(List<Value> val) => applyFunc(val, Tanh);
		public static Value ReLU(Value val) => val.ReLU();
		public static List<Value> ReLU(List<Value> val) => applyFunc(val, ReLU);
		public static Value Sigmoid(Value val) => val.Sigmoid();
		public static List<Value> Sigmoid(List<Value> val) => applyFunc(val, Sigmoid);
		public static Value Identity(Value val) => val;
		public static List<Value> Identity(List<Value> val) => applyFunc(val, Identity);
        public static List<Value> Concat(List<Value> arr1, List<Value> arr2)
		{
			List<Value> result = new List<Value>(arr1.Count + arr2.Count);
			result.AddRange(arr1);
			result.AddRange(arr2);
			return result;
		}
		public static List<Value> SoftMax(List<Value> values)
		{
			Value sum = 0;
			foreach (Value v in values) sum += v.Exp();
			List<Value> output = new List<Value>();
			foreach (Value item in values) output.Add(item.Exp() / sum);
			return output;
		}
        public static List<List<Value>> Matmul(List<List<Value>> a, List<List<Value>> b)
        {
            int n = a.Count;                 
            int m = a[0].Count;              
            int p = b[0].Count;              
			Debug.Assert(b.Count == m, $"Matrix dimension mismatch: A is {n}x{m}, but B is {b.Count}x{p}");
            List<List<Value>> output = new List<List<Value>>(n);
            for (int i = 0; i < n; i++)
            {
                List<Value> row = new List<Value>(p);
                for (int j = 0; j < p; j++)
                {
                    Value sum = new Value(0);
                    for (int k = 0; k < m; k++) sum += a[i][k] * b[k][j];
                    row.Add(sum);
                }
                output.Add(row);
            }

            return output;
        }
		public static Value Dot(List<Value> a, List<Value> b)
		{
			Debug.Assert(a.Count == b.Count, "Vector dimension mismatch");
			Value sum = new Value(0);
			for (int i = 0; i < a.Count; i++)
				sum += a[i] * b[i];
			return sum;
		}
		public static List<Value> Add(this List<Value> a, List<Value> b)
        {
            Debug.Assert(a.Count == b.Count, $"Vector length mismatch: a has {a.Count} elements, b has {b.Count} elements");
            List<Value> output = new List<Value>(a.Count);
            for (int i = 0; i < a.Count; i++) output.Add(a[i] + b[i]);

			return output;
        }
		public static List<Value> Mul(List<Value> a, List<Value> b)
		{
			Debug.Assert(a.Count == b.Count, $"Vector length mismatch: a has {a.Count} elements, b has {b.Count} elements");
			List<Value> output = new List<Value>(a.Count);
			for (int i = 0; i < a.Count; i++) output.Add(a[i] * b[i]);
			return output;
		}
		public static List<Value> Sub(List<Value> a, List<Value> b)
		{
			Debug.Assert(a.Count == b.Count, $"Vector length mismatch: a has {a.Count} elements, b has {b.Count} elements");
			List<Value> output = new List<Value>(a.Count);
			for (int i = 0; i < a.Count; i++) output.Add(a[i] - b[i]);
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
		private static List<Value> applyFunc(List<Value> val, Func<Value, Value> func)
		{
			List<Value> output = new List<Value>();
			foreach (Value v in val) output.Add(func(v));
			return output;
		}
		public static List<Value> ConstantVector(Value value, int x_dim)
		{
			List<Value> output = new List<Value>(x_dim);
			for (int i = 0; i < x_dim; i++) output.Add(value.data);
			return output;
		}
		public static List<List<Value>> ConstantMatrix(Value value, int x_dim, int y_dim)
		{
			List<List<Value>> output = new List<List<Value>>(y_dim);
			for (int i = 0; i < y_dim; i++) output.Add(ConstantVector(value, x_dim));
			return output;
		}
		public static int multinomial(List<double> p)
		{
			double sum = p.Sum();
			double rand = RandomGen.GetDoubleInRange(0, sum);
			double cumulative = 0.0;
			for (int i = 0; i < p.Count; i++)
			{
				cumulative += p[i];
				if (rand <= cumulative) return i;
			}
			return p.Count - 1;
		}
		public static int multinomial(List<Value> p)
		{
			return multinomial(p.Select(x => x.data).ToList());
		}
	}
}
