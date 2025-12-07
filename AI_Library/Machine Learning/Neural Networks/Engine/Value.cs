using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks.Engine
{
	public class Value
	{
		public double data;
		public double grad;
		public bool requires_grad;
		private List<Value> _prev = new List<Value>();
		private Action? _backward;
		public string label;

		public Value(double _data, List<Value>? children = null, string _label = "", bool _requires_grad = true)
		{
			if (children != null) { _prev = children; }
			data = _data;
			grad = 0.0;
			label = _label;
			requires_grad = _requires_grad;
		}
		public Value Pow(double other) => this ^ other;
		public Value Tanh()
		{
			double t = (Math.Exp(2 * data) - 1) / (Math.Exp(2 * data) + 1);
			Value output = new Value(t, [this]);
			void _backward()
			{
				grad += (1 - Math.Pow(t, 2)) * output.grad;
			}
			output._backward = _backward;
			return output;
		}
		public Value Sigmoid()
		{
			return 1 / (1 + (-this).Exp());
		}
		public Value ReLU()
		{
			Value output = new Value(data >  0 ? data : 0, [this]);
			void _backward()
			{
				grad += (data > 0 ? 1 : 0 ) * output.grad;
			}
			output._backward = _backward;
			return output;
		}
		public Value Exp()
		{
			Value output = new Value(Math.Exp(data), [this]);
			void _backward()
			{
				grad += output.data * output.grad;
			}
			output._backward = _backward;
			return output;
		}
		public Value Log()
		{
			Value output = new Value(Math.Log(data), [this]);
			void _backward()
			{
				grad += 1 / data * output.grad;
			}
			output._backward = _backward;
			return output;
		}
		public void Backward()
		{
			List<Value> topo = new List<Value>();
			HashSet<Value> visited = new HashSet<Value>();
			void build_topo(Value v)
			{
				if(visited.Contains(v)) return;
				visited.Add(v); 
				foreach (Value child in v._prev) build_topo(child);
				if(v.requires_grad) topo.Add(v);
			}
			build_topo(this);
			topo.Reverse();
			grad = 1.0;
			foreach (Value node in topo) if (node._backward != null && node.requires_grad) node._backward();
		}
		public override string ToString()
		{
			string str = $"Value(data={data:F4}";
			if (requires_grad) str += $"; grad={grad:F4}";
			str += $"; requires_grad ={requires_grad}";
			if (label != "") str += $"; label={label})";
			str += ")";
			return str;
		}  

		public static implicit operator Value(double v) => new Value(v);
		public static implicit operator Value(int v) => new Value(v);
		public static Value operator +(Value curr, Value other) 
		{
			Value output = new Value(curr.data + other.data, [curr, other]);
			void _backward()
			{
				curr.grad += 1.0 * output.grad;
				other.grad += 1.0 * output.grad;
			}
			output._backward = _backward;
			return output;
		}
		public static Value operator *(Value curr, Value other)
		{
			Value output = new Value(curr.data * other.data, [curr, other]);
			void _backward()
			{
				curr.grad += other.data * output.grad;
				other.grad += curr.data * output.grad;
			}
			output._backward = _backward;
			return output;
		}
		public static Value operator ^(Value curr, double other)
		{
			Value output = new Value(Math.Pow(curr.data, other), [curr]);
			void _backward()
			{
				curr.grad += other * Math.Pow(curr.data, other - 1) * output.grad;
			}
			output._backward = _backward;
			return output;
		}
		public static Value operator -(Value curr, Value other) => curr + -other;
		public static Value operator -(Value curr) => curr* -1;
		public static Value operator /(Value curr, Value other) => curr * (other^-1);
		
	}
}
